import argparse
import os
import sys
import time

import numpy as np
import torch
import torch.distributed as dist
from config import Config, get_config
from kernels.sampling import greedy_sampling, greedy_sampling_with_embedding
from kernels.transformer_layer import transformer_layer
from nkipy.runtime import DeviceKernel, DeviceTensor
from safetensors.torch import load_file
from transformers import AutoTokenizer
from utils import print_log

BUILD_DIR = "./build"
USE_NKI_RMSNORM = True


class GptOss20BModel:
    def __init__(self, model_weights, config: Config):
        """Initialize the model with weights and configuration"""
        self.config = config

        self.tok_embedding = model_weights.get("tok_embedding")

        self.kernel_cte = None
        self.kernel_cte_greedy_sampling = None
        self.kernel_cte_greedy_sampling_embed = None
        self.kernel_tkg = None
        self.kernel_tkg_greedy_sampling = None
        self.kernel_tkg_greedy_sampling_embed = None

        self.norm_weight = None
        self.lm_head_weight = None
        self.tok_embedding_device = None

        self._prepare_tensors(model_weights)
        self._prepare_kernels()

    def _prepare_tensors(self, weights):
        """Prepare all resources needed by the model"""

        t = time.time()
        print_log("Preparing Tensors")

        n_local_kv_heads = max(1, self.config.num_kv_heads // dist.get_world_size())

        cache_k = np.zeros(
            (
                self.config.max_batch_size,
                self.config.max_seq_len,
                n_local_kv_heads,
                self.config.head_dim,
            ),
            dtype=self.config.dtype,
        )
        cache_v = np.zeros(
            (
                self.config.max_batch_size,
                self.config.max_seq_len,
                n_local_kv_heads,
                self.config.head_dim,
            ),
            dtype=self.config.dtype,
        )

        norm_weight = weights.get("norm_weight")
        lm_head_weight = weights.get("lm_head_weight")

        self.layer_tensors = []
        for layer_id in range(self.config.num_layers):
            qkv_weight = weights.get(f"layers.{layer_id}.qkv_weight")
            qkv_bias = weights.get(f"layers.{layer_id}.qkv_bias")
            o_weight = weights.get(f"layers.{layer_id}.o_weight")
            o_bias = weights.get(f"layers.{layer_id}.o_bias")
            gate_up_weight = weights.get(f"layers.{layer_id}.gate_up_weight")
            gate_up_bias = weights.get(f"layers.{layer_id}.gate_up_bias")
            down_weight = weights.get(f"layers.{layer_id}.down_weight")
            down_bias = weights.get(f"layers.{layer_id}.down_bias")
            router_weight = weights.get(f"layers.{layer_id}.router_weight")
            router_bias = weights.get(f"layers.{layer_id}.router_bias")
            input_weight = weights.get(f"layers.{layer_id}.input_weight")
            post_attention_weight = weights.get(
                f"layers.{layer_id}.post_attention_weight"
            )

            self.layer_tensors.append(
                {
                    "qkv_weight": DeviceTensor.from_torch(
                        qkv_weight, f"qkv_weight_L{layer_id}"
                    ),
                    "qkv_bias": DeviceTensor.from_torch(
                        qkv_bias, f"qkv_bias_L{layer_id}"
                    ),
                    "o_weight": DeviceTensor.from_torch(
                        o_weight, f"o_weight_L{layer_id}"
                    ),
                    "o_bias": DeviceTensor.from_torch(
                        o_bias, f"o_bias_L{layer_id}"
                    ),
                    "gate_up_weight": DeviceTensor.from_torch(
                        gate_up_weight, f"gate_up_weight_L{layer_id}"
                    ),
                    "gate_up_bias": DeviceTensor.from_torch(
                        gate_up_bias, f"gate_up_bias_L{layer_id}"
                    ),
                    "down_weight": DeviceTensor.from_torch(
                        down_weight, f"down_weight_L{layer_id}"
                    ),
                    "down_bias": DeviceTensor.from_torch(
                        down_bias, f"down_bias_L{layer_id}"
                    ),
                    "router_weight": DeviceTensor.from_torch(
                        router_weight, f"router_weight_L{layer_id}"
                    ),
                    "router_bias": DeviceTensor.from_torch(
                        router_bias, f"router_bias_L{layer_id}"
                    ),
                    "input_weight": DeviceTensor.from_torch(
                        input_weight, f"input_weight_L{layer_id}"
                    ),
                    "post_attention_weight": DeviceTensor.from_torch(
                        post_attention_weight,
                        f"post_attention_weight_L{layer_id}",
                    ),
                    "cache_k": DeviceTensor.from_numpy(cache_k, f"cache_k_L{layer_id}"),
                    "cache_v": DeviceTensor.from_numpy(cache_v, f"cache_v_L{layer_id}"),
                }
            )

        self.norm_weight = DeviceTensor.from_torch(norm_weight, "norm_weight")
        self.lm_head_weight = DeviceTensor.from_torch(lm_head_weight, "lm_head_weight")

        self.tok_embedding_device = DeviceTensor.from_torch(
            self.tok_embedding, "tok_embedding"
        )

        print_log(f"--> Finished Preparing Tensors in {time.time() - t:.2f}s")

    def _prepare_kernels(self):
        """Compile and load model kernels"""

        t = time.time()
        print_log("Preparing kernels")

        x_context = DeviceTensor.from_numpy(
            np.empty(
                shape=(
                    self.config.max_batch_size,
                    self.config.context_len,
                    self.config.hidden_size,
                ),
                dtype=self.config.dtype,
            ),
            "x_context",
        )
        x_token = DeviceTensor.from_numpy(
            np.empty(
                shape=(self.config.max_batch_size, 1, self.config.hidden_size),
                dtype=self.config.dtype,
            ),
            "x_token",
        )
        start_pos = DeviceTensor.from_numpy(
            np.empty(shape=(1), dtype=np.int32), "start_pos"
        )

        # Context encoding kernel (layer 0 as representative)
        self.kernel_cte = DeviceKernel.compile_and_load(
            transformer_layer,
            name="cte_layer",
            x=x_context,
            start_pos=None,
            qkv_weight=self.layer_tensors[0]["qkv_weight"],
            qkv_bias=self.layer_tensors[0]["qkv_bias"],
            o_weight=self.layer_tensors[0]["o_weight"],
            o_bias=self.layer_tensors[0]["o_bias"],
            input_weight=self.layer_tensors[0]["input_weight"],
            cache_k=self.layer_tensors[0]["cache_k"],
            cache_v=self.layer_tensors[0]["cache_v"],
            post_attention_weight=self.layer_tensors[0]["post_attention_weight"],
            router_weight=self.layer_tensors[0]["router_weight"],
            router_bias=self.layer_tensors[0]["router_bias"],
            gate_up_weight=self.layer_tensors[0]["gate_up_weight"],
            gate_up_bias=self.layer_tensors[0]["gate_up_bias"],
            down_weight=self.layer_tensors[0]["down_weight"],
            down_bias=self.layer_tensors[0]["down_bias"],
            configs=self.config,
            layer_idx=0,
            build_dir=BUILD_DIR,
            additional_compiler_args=self.config.additional_compiler_args_nkipy,
        )

        self.kernel_tkg_greedy_sampling = DeviceKernel.compile_and_load(
            greedy_sampling,
            name="tkg_greedy_sampling",
            h=x_token,
            norm_weight=self.norm_weight,
            lm_head_weight=self.lm_head_weight,
            configs=self.config,
            use_nki_rmsnorm=USE_NKI_RMSNORM,
            build_dir=BUILD_DIR,
            additional_compiler_args=self.config.additional_compiler_args_nkipy,
        )
        self.kernel_cte_greedy_sampling = DeviceKernel.compile_and_load(
            greedy_sampling,
            name="cte_greedy_sampling",
            h=x_context,
            norm_weight=self.norm_weight,
            lm_head_weight=self.lm_head_weight,
            configs=self.config,
            use_nki_rmsnorm=USE_NKI_RMSNORM,
            build_dir=BUILD_DIR,
            additional_compiler_args=self.config.additional_compiler_args_nkipy,
        )

        self.kernel_tkg = DeviceKernel.compile_and_load(
            transformer_layer,
            name="tkg_layer",
            x=x_token,
            start_pos=start_pos,
            qkv_weight=self.layer_tensors[0]["qkv_weight"],
            qkv_bias=self.layer_tensors[0]["qkv_bias"],
            o_weight=self.layer_tensors[0]["o_weight"],
            o_bias=self.layer_tensors[0]["o_bias"],
            input_weight=self.layer_tensors[0]["input_weight"],
            cache_k=self.layer_tensors[0]["cache_k"],
            cache_v=self.layer_tensors[0]["cache_v"],
            post_attention_weight=self.layer_tensors[0]["post_attention_weight"],
            router_weight=self.layer_tensors[0]["router_weight"],
            router_bias=self.layer_tensors[0]["router_bias"],
            gate_up_weight=self.layer_tensors[0]["gate_up_weight"],
            gate_up_bias=self.layer_tensors[0]["gate_up_bias"],
            down_weight=self.layer_tensors[0]["down_weight"],
            down_bias=self.layer_tensors[0]["down_bias"],
            configs=self.config,
            layer_idx=0,
            build_dir=BUILD_DIR,
            additional_compiler_args=self.config.additional_compiler_args_nkipy,
        )

        self.kernel_tkg_greedy_sampling_embed = DeviceKernel.compile_and_load(
            greedy_sampling_with_embedding,
            name="tkg_greedy_sampling_embed",
            h=x_token,
            norm_weight=self.norm_weight,
            lm_head_weight=self.lm_head_weight,
            tok_embedding=self.tok_embedding_device,
            configs=self.config,
            use_nki_rmsnorm=USE_NKI_RMSNORM,
            build_dir=BUILD_DIR,
            additional_compiler_args=self.config.additional_compiler_args_nkipy,
        )
        self.kernel_cte_greedy_sampling_embed = DeviceKernel.compile_and_load(
            greedy_sampling_with_embedding,
            name="cte_greedy_sampling_embed",
            h=x_context,
            norm_weight=self.norm_weight,
            lm_head_weight=self.lm_head_weight,
            tok_embedding=self.tok_embedding_device,
            configs=self.config,
            use_nki_rmsnorm=USE_NKI_RMSNORM,
            build_dir=BUILD_DIR,
            additional_compiler_args=self.config.additional_compiler_args_nkipy,
        )

        print_log(
            f"--> Finished Kernel Compilation and Loading in {time.time() - t:.2f}s"
        )

    def generate(self, input_ids, double_buffering=True):
        """Run inference and generate tokens."""
        context_len = self.config.context_len
        B = self.config.max_batch_size

        hidden_states = DeviceTensor.from_torch(
            self.tok_embedding[input_ids], "hidden_states"
        )

        # Context encoding phase
        for i in range(self.config.num_layers):
            self.kernel_cte(
                inputs={
                    "x": hidden_states,
                    "qkv_weight": self.layer_tensors[i]["qkv_weight"],
                    "qkv_bias": self.layer_tensors[i]["qkv_bias"],
                    "o_weight": self.layer_tensors[i]["o_weight"],
                    "o_bias": self.layer_tensors[i]["o_bias"],
                    "input_weight": self.layer_tensors[i]["input_weight"],
                    "cache_k.must_alias_input": self.layer_tensors[i]["cache_k"],
                    "cache_v.must_alias_input": self.layer_tensors[i]["cache_v"],
                    "post_attention_weight": self.layer_tensors[i][
                        "post_attention_weight"
                    ],
                    "router_weight": self.layer_tensors[i]["router_weight"],
                    "router_bias": self.layer_tensors[i]["router_bias"],
                    "gate_up_weight": self.layer_tensors[i]["gate_up_weight"],
                    "gate_up_bias": self.layer_tensors[i]["gate_up_bias"],
                    "down_weight": self.layer_tensors[i]["down_weight"],
                    "down_bias": self.layer_tensors[i]["down_bias"],
                },
                outputs={
                    "output0": hidden_states,
                    "cache_k": self.layer_tensors[i]["cache_k"],
                    "cache_v": self.layer_tensors[i]["cache_v"],
                },
            )

        if double_buffering:
            yield from self._generate_double_buffered(hidden_states)
        else:
            yield from self._generate_baseline(hidden_states)

    def _run_tkg_layers(self, hidden_states, start_pos):
        """Run all token-generation transformer layers."""
        for i in range(self.config.num_layers):
            self.kernel_tkg(
                inputs={
                    "x": hidden_states,
                    "start_pos": start_pos,
                    "qkv_weight": self.layer_tensors[i]["qkv_weight"],
                    "qkv_bias": self.layer_tensors[i]["qkv_bias"],
                    "o_weight": self.layer_tensors[i]["o_weight"],
                    "o_bias": self.layer_tensors[i]["o_bias"],
                    "input_weight": self.layer_tensors[i]["input_weight"],
                    "cache_k.must_alias_input": self.layer_tensors[i]["cache_k"],
                    "cache_v.must_alias_input": self.layer_tensors[i]["cache_v"],
                    "post_attention_weight": self.layer_tensors[i][
                        "post_attention_weight"
                    ],
                    "router_weight": self.layer_tensors[i]["router_weight"],
                    "router_bias": self.layer_tensors[i]["router_bias"],
                    "gate_up_weight": self.layer_tensors[i]["gate_up_weight"],
                    "gate_up_bias": self.layer_tensors[i]["gate_up_bias"],
                    "down_weight": self.layer_tensors[i]["down_weight"],
                    "down_bias": self.layer_tensors[i]["down_bias"],
                },
                outputs={
                    "output0": hidden_states,
                    "cache_k": self.layer_tensors[i]["cache_k"],
                    "cache_v": self.layer_tensors[i]["cache_v"],
                },
            )

    def _generate_double_buffered(self, hidden_states):
        context_len = self.config.context_len
        B = self.config.max_batch_size

        next_id_bufs = [
            DeviceTensor.from_numpy(np.array([[0]], dtype=np.uint32), "next_id_0"),
            DeviceTensor.from_numpy(np.array([[0]], dtype=np.uint32), "next_id_1"),
        ]
        decode_hidden = DeviceTensor.from_numpy(
            np.empty(
                shape=(B, 1, self.config.hidden_size),
                dtype=self.config.dtype,
            ),
            "decode_hidden",
        )

        cur_buf = 0
        self.kernel_cte_greedy_sampling_embed(
            inputs={
                "h": hidden_states,
                "norm_weight": self.norm_weight,
                "lm_head_weight": self.lm_head_weight,
                "tok_embedding": self.tok_embedding_device,
            },
            outputs={
                "output0": next_id_bufs[cur_buf],
                "output1": decode_hidden,
            },
        )

        for pos in range(context_len, context_len + self.config.max_new_tokens):
            prev_buf = cur_buf
            cur_buf = 1 - cur_buf

            t_start_pos = DeviceTensor.from_numpy(np.array([pos], dtype=np.int32))
            self._run_tkg_layers(decode_hidden, t_start_pos)

            self.kernel_tkg_greedy_sampling_embed(
                inputs={
                    "h": decode_hidden,
                    "norm_weight": self.norm_weight,
                    "lm_head_weight": self.lm_head_weight,
                    "tok_embedding": self.tok_embedding_device,
                },
                outputs={
                    "output0": next_id_bufs[cur_buf],
                    "output1": decode_hidden,
                },
            )

            next_id_torch = (
                next_id_bufs[prev_buf].torch().reshape(B, 1).to(dtype=torch.int)
            )
            yield next_id_torch

        next_id_torch = next_id_bufs[cur_buf].torch().reshape(B, 1).to(dtype=torch.int)
        yield next_id_torch

    def _generate_baseline(self, hidden_states):
        context_len = self.config.context_len
        B = self.config.max_batch_size

        next_id = DeviceTensor.from_numpy(np.array([[0]], dtype=np.uint32), "next_id")

        self.kernel_cte_greedy_sampling(
            inputs={
                "h": hidden_states,
                "norm_weight": self.norm_weight,
                "lm_head_weight": self.lm_head_weight,
            },
            outputs={"output0": next_id},
        )
        next_id_torch = next_id.torch().reshape(B, 1).to(dtype=torch.int)
        yield next_id_torch

        t_start_pos = DeviceTensor.from_numpy(
            np.array([context_len], dtype=np.int32), "start_pos"
        )
        hidden_states = DeviceTensor.from_torch(
            self.tok_embedding[next_id_torch], "h0/res1"
        )

        for pos in range(context_len, context_len + self.config.max_new_tokens):
            t_start_pos.write_from_numpy(np.array([pos], dtype=np.int32))
            hidden_states.write_from_torch(self.tok_embedding[next_id_torch])

            self._run_tkg_layers(hidden_states, t_start_pos)

            self.kernel_tkg_greedy_sampling(
                inputs={
                    "h": hidden_states,
                    "norm_weight": self.norm_weight,
                    "lm_head_weight": self.lm_head_weight,
                },
                outputs={"output0": next_id},
            )

            next_id_torch = next_id.torch().reshape(B, 1).to(dtype=torch.int)
            yield next_id_torch


def load_model(args):
    """Initialize distributed environment, load weights, and build a GptOss20BModel."""
    os.environ["TOKENIZERS_PARALLELISM"] = "true"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["NEURON_RT_ROOT_COMM_ID"] = "localhost:61239"

    dist.init_process_group()
    torch.set_num_threads(128 // dist.get_world_size())
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    os.environ["NEURON_RT_VISIBLE_CORES"] = str(dist.get_rank())

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model_inputs = tokenizer(args.prompt, return_tensors="np")
    input_ids = model_inputs["input_ids"]
    config = get_config(args.model, input_ids.shape[1], args.max_new_tokens)

    print_log("Loading Model Weights")

    shard_path = os.path.join(args.checkpoint, f"shard_{dist.get_rank()}.safetensors")
    weights = load_file(shard_path, device="cpu")

    double_buffering = getattr(args, "double_buffering", True)

    model = GptOss20BModel(weights, config)

    # warming
    start = time.time()
    print_log("Warming model")
    t = 0
    for id in model.generate(input_ids, double_buffering=double_buffering):
        if t == 1:
            break
        t += 1
    print_log(f"--> Finished warming the model in {time.time() - start:.2f}s")

    return model, input_ids, tokenizer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-n", "--max-new-tokens", type=int, default=16)
    parser.add_argument("prompt", nargs="?", default="The capital of France is")
    parser.add_argument("--checkpoint", default="/kaena/gpt_oss_20b_shards_TP8")
    parser.add_argument("--model", default=os.path.expanduser("~/models/gpt-oss-20b"))
    parser.add_argument(
        "--no-double-buffering",
        action="store_true",
        help="Disable fused embedding + double-buffered decoding",
    )
    args = parser.parse_args()
    args.double_buffering = not args.no_double_buffering

    model, input_ids, tokenizer = load_model(args)

    dist.barrier()
    start = time.time()
    t = 0
    if dist.get_rank() == 0:
        print(f"\n{args.prompt}", end="")
    for id in model.generate(input_ids, double_buffering=args.double_buffering):
        if t == 0:
            first_token_time = time.time()
        t += 1
        output_id = id[0].tolist()
        if output_id[-1] in [200002]:  # EOS token
            print_log("Found EOS token, stop early")
            break
        if dist.get_rank() == 0:
            print(tokenizer.decode(output_id), end="")
            sys.stdout.flush()

    end_time = time.time()

    ttft = first_token_time - start
    decoding_time = end_time - first_token_time
    tokens_per_second = t / decoding_time
    if dist.get_rank() == 0:
        print(f"\nTime to first token: {ttft:.2f}s")
        print(f"Decoding tokens per second: {tokens_per_second:.2f}")


if __name__ == "__main__":
    main()
