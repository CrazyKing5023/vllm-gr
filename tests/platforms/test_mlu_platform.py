# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Host contracts on the pinned vendor Python environment."""

import json
from contextlib import nullcontext
from dataclasses import asdict
from importlib.util import find_spec
from types import SimpleNamespace
from unittest import TestCase, main, skipUnless
from unittest.mock import Mock, patch, sentinel

import pytest

pytestmark = [pytest.mark.mlu_test, pytest.mark.l1]


@skipUnless(find_spec("vllm_mlu") is not None, "requires the Cambricon vLLM runtime")
class PlatformTest(TestCase):
    def test_prepare_loads_the_vendor_hooks(self) -> None:
        from vllm_gr.platforms.mlu import platform

        with (
            patch.object(platform, "import_module") as load,
            patch(
                "vllm_gr.platforms.mlu.config_patch.apply_mlu_config_patch", return_value=1
            ) as install,
        ):
            self.assertEqual(platform.MLUGRPlatform().prepare_gr_engine(), 1)
            load.assert_called_once_with("vllm_mlu.mlu_hijack")
            install.assert_called_once_with()

    def test_accepts_exact_runtime_versions_and_only_recorded_ops_builds(self) -> None:
        from vllm_gr.platforms import compat
        from vllm_gr.platforms.mlu.platform import MLUGRPlatform

        versions = {
            "vllm": "0.33.0+mlu0.18.0.pt214",
            "vllm-mlu": "0.18.0+vllm0.33.0.pt214",
            "torch": "2.14.0+cpu",
            "torch-mlu": "1.35.1+torch2.14.0",
            "triton": "3.4.0+mlu2.1.4",
            "torch_mlu_ops": "1.15.1+torch2.14.0",
        }
        with patch.object(compat, "installed_version", side_effect=versions.get):
            service = MLUGRPlatform()
            self.assertEqual(service.check_environment(), versions)

            versions["torch_mlu_ops"] = "1.14.1+torch2.14.0"
            with self.assertLogs(compat.__name__, "WARNING") as logs:
                self.assertEqual(service.check_environment(), versions)
            self.assertIn("provisional", logs.output[0])

            versions["vllm"] = "0.33.0"
            with self.assertRaisesRegex(RuntimeError, "requires vllm build"):
                service.check_environment()

    def test_native_attention_delegates_and_gr_custom_resolves_to_beam(self) -> None:
        from vllm.v1.attention.backends.registry import AttentionBackendEnum

        from vllm_gr.platforms import interface
        from vllm_gr.platforms.mlu import platform

        service = platform.MLUGRPlatform
        with (
            patch.object(
                platform.MLUPlatform, "get_attn_backend_cls", return_value="native"
            ) as native,
            patch.object(interface, "_building_gr_attention_engine", return_value=False) as marker,
        ):
            for selected in (None, AttentionBackendEnum.CUSTOM):
                self.assertEqual(
                    service.get_attn_backend_cls(selected, sentinel.geometry, 16), "native"
                )
                native.assert_called_once_with(
                    selected, attn_selector_config=sentinel.geometry, num_heads=16
                )
                native.reset_mock()

            marker.return_value = True
            self.assertEqual(
                service.get_attn_backend_cls(AttentionBackendEnum.CUSTOM, sentinel.geometry, 16),
                "vllm_gr.v1.attention.backends.beam_attn_mlu.MLUBeamAttentionBackend",
            )
            native.assert_not_called()

    def test_validate_fixed_width_against_catalog_request_and_physical_rows(self) -> None:
        from vllm_gr.platforms.errors import GRDeviceRequestError
        from vllm_gr.platforms.mlu import platform

        service = platform.MLUGRPlatform()
        config = SimpleNamespace(
            use_v2_model_runner=True,
            model_config=SimpleNamespace(
                enforce_eager=True,
                dtype="torch.bfloat16",
                max_model_len=256,
                hf_config=SimpleNamespace(model_type="qwen3"),
            ),
            cache_config=SimpleNamespace(cache_dtype="auto"),
            scheduler_config=SimpleNamespace(max_num_batched_tokens=256),
        )
        with (
            patch.object(platform.GRConfig, "from_vllm_config") as from_config,
            patch.object(platform, "runtime_constraint_table") as get_table,
            patch("vllm_gr.v1.core.sched.mlu_scheduler.configure_gr_scheduler") as setup_scheduler,
        ):
            for width in (1, 4, 32, 128):
                with self.subTest(width=width):
                    deployment = SimpleNamespace(
                        beam_batch_sizes=(1,),
                        beam_width=(width,) * 3,
                        candidate_width=(width,) * 3,
                        result_width=1,
                        prefill_graph_enabled=False,
                        mlu_paged_decode=False,
                        mlu_streaming_head=False,
                        head_slice=0,
                    )
                    from_config.return_value = SimpleNamespace(
                        beam_max_width=width,
                        beam_candidate_width=None,
                        attention_backend=platform.GRAttentionBackend.CUSTOM,
                        deployment=deployment,
                        beam_max_decode_steps=3,
                        beam_worker_decision=True,
                        beam_graph_enabled=False,
                        beam_sid_stage_vocab=None,
                        constraint=SimpleNamespace(mode=platform.ConstraintMode.TABLE),
                    )
                    get_table.return_value = SimpleNamespace(
                        enabled=True,
                        backend=platform.ConstraintBackendKind.PLATFORM,
                        format=platform.CONSTRAINT_TABLE_FORMAT,
                        max_top_k=width,
                    )
                    self.assertIsNone(service.check_and_update_gr_config(config))
                    request = SimpleNamespace(
                        items=(SimpleNamespace(trie_id=0),),
                        beam_params=SimpleNamespace(
                            beam_width=width,
                            candidate_width=width,
                            dynamic_beam_widths=None,
                            per_parent_beam_widths=None,
                            max_tokens=3,
                            temperature=0.0,
                        ),
                        output_options=SimpleNamespace(num_return_sequences=1),
                    )
                    self.assertIsNone(service.validate_gr_request(config, request))
                    request.items[0].trie_id = 1
                    with self.assertRaisesRegex(GRDeviceRequestError, "single-Trie"):
                        service.validate_gr_request(config, request)
                    with patch.object(
                        get_table.return_value,
                        "format",
                        platform.MULTI_TRIE_CONSTRAINT_TABLE_FORMAT,
                    ):
                        self.assertIsNone(service.check_and_update_gr_config(config))
                        self.assertIsNone(service.validate_gr_request(config, request))
                    request.items[0].trie_id = 0
                    request.beam_params.beam_width = width + 1
                    with self.assertRaises(GRDeviceRequestError):
                        service.validate_gr_request(config, request)
                    deployment.mlu_paged_decode = True
                    if width > 1:
                        self.assertIsNone(service.check_and_update_gr_config(config))
                        with (
                            patch.object(config.model_config.hf_config, "model_type", "qwen2"),
                            self.assertRaisesRegex(ValueError, "mlu_paged_decode requires"),
                        ):
                            service.check_and_update_gr_config(config)
                    else:
                        with self.assertRaisesRegex(ValueError, "mlu_paged_decode requires"):
                            service.check_and_update_gr_config(config)
                    deployment.mlu_paged_decode = False

            self.assertEqual(setup_scheduler.call_count, 11)
            config.scheduler_config.max_num_batched_tokens = 127
            with self.assertRaisesRegex(ValueError, "128 physical Decode rows"):
                service.check_and_update_gr_config(config)
            get_table.return_value.max_top_k = 32
            with self.assertRaisesRegex(ValueError, "max_top_k >= 128"):
                service.check_and_update_gr_config(config)

    def test_admit_catalog_eager_beam_batch(self) -> None:
        from vllm_gr.platforms.errors import GRDeviceRequestError
        from vllm_gr.platforms.mlu import platform

        service = platform.MLUGRPlatform()
        scheduler = SimpleNamespace(max_num_batched_tokens=16, max_num_seqs=4)
        config = SimpleNamespace(
            use_v2_model_runner=True,
            model_config=SimpleNamespace(
                enforce_eager=True,
                dtype="torch.bfloat16",
                max_model_len=256,
                hf_config=SimpleNamespace(model_type="qwen3"),
            ),
            cache_config=SimpleNamespace(cache_dtype="auto"),
            scheduler_config=scheduler,
        )
        deployment = SimpleNamespace(
            beam_batch_sizes=(1, 2, 4),
            beam_width=(4, 4, 4),
            candidate_width=(4, 4, 4),
            result_width=4,
            prefill_graph_enabled=False,
            mlu_paged_decode=True,
            mlu_streaming_head=False,
            head_slice=0,
        )
        gr = SimpleNamespace(
            beam_max_width=4,
            beam_candidate_width=None,
            attention_backend=platform.GRAttentionBackend.CUSTOM,
            deployment=deployment,
            beam_max_decode_steps=3,
            beam_worker_decision=True,
            beam_graph_enabled=False,
            beam_sid_stage_vocab=None,
            constraint=SimpleNamespace(mode=platform.ConstraintMode.TABLE),
        )
        table = SimpleNamespace(
            enabled=True,
            backend=platform.ConstraintBackendKind.PLATFORM,
            format=platform.CONSTRAINT_TABLE_FORMAT,
            max_top_k=4,
        )
        request = SimpleNamespace(
            items=(),
            beam_params=SimpleNamespace(
                beam_width=4,
                candidate_width=4,
                dynamic_beam_widths=None,
                per_parent_beam_widths=None,
                max_tokens=3,
                temperature=0.0,
            ),
            output_options=SimpleNamespace(num_return_sequences=4),
        )
        with (
            patch.object(platform.GRConfig, "from_vllm_config", return_value=gr),
            patch.object(platform, "runtime_constraint_table", return_value=table),
            patch("vllm_gr.v1.core.sched.mlu_scheduler.configure_gr_scheduler"),
        ):
            service.check_and_update_gr_config(config)
            self.assertEqual(service.get_beam_limits(config).max_decode_rows, 16)
            for size in (1, 2, 4):
                request.items = tuple(SimpleNamespace(trie_id=0) for _ in range(size))
                service.validate_gr_request(config, request)
            request.items[-1].trie_id = 1
            with self.assertRaisesRegex(GRDeviceRequestError, "single-Trie"):
                service.validate_gr_request(config, request)
            with patch.object(table, "format", platform.MULTI_TRIE_CONSTRAINT_TABLE_FORMAT):
                service.validate_gr_request(config, request)
            with patch.object(deployment, "beam_batch_sizes", (1, 2)):
                self.assertEqual(service.get_beam_limits(config).max_decode_rows, 8)
                with self.assertRaisesRegex(GRDeviceRequestError, "startup Beam batch size"):
                    service.validate_gr_request(config, request)
            with (
                patch.object(deployment, "beam_batch_sizes", (1, 9)),
                self.assertRaisesRegex(ValueError, "supports Beam batch sizes"),
            ):
                service.check_and_update_gr_config(config)
            with (
                patch.object(deployment, "mlu_paged_decode", False),
                patch.object(config.model_config.hf_config, "model_type", "qwen2"),
                self.assertRaisesRegex(
                    ValueError, "mlu_paged_decode requires a Qwen3 Beam profile"
                ),
            ):
                service.check_and_update_gr_config(config)
            with (
                patch.object(gr, "beam_max_width", 1),
                patch.object(deployment, "beam_width", (1, 1, 1)),
                patch.object(deployment, "candidate_width", (1, 1, 1)),
                patch.object(deployment, "result_width", 1),
            ):
                with self.assertRaisesRegex(ValueError, "mlu_paged_decode requires"):
                    service.check_and_update_gr_config(config)
                with patch.object(deployment, "mlu_paged_decode", False):
                    self.assertIsNone(service.check_and_update_gr_config(config))
                    self.assertEqual(service.get_beam_limits(config).max_decode_rows, 4)
            with (
                patch.object(deployment, "prefill_graph_enabled", True),
                self.assertRaisesRegex(ValueError, "Prefill graphs require GR Decode graphs"),
            ):
                service.check_and_update_gr_config(config)
            with (
                patch.object(deployment, "mlu_streaming_head", True),
                self.assertRaisesRegex(ValueError, "mlu_streaming_head requires"),
            ):
                service.check_and_update_gr_config(config)
            for width in (32, 128):
                with (
                    self.subTest(width=width),
                    patch.object(gr, "beam_max_width", width),
                    patch.object(deployment, "mlu_streaming_head", True),
                    patch.object(table, "max_top_k", width),
                    patch.object(scheduler, "max_num_batched_tokens", 4 * width),
                    patch.object(request.beam_params, "beam_width", width),
                    patch.object(request.beam_params, "candidate_width", width),
                ):
                    service.check_and_update_gr_config(config)
                    self.assertEqual(service.get_beam_limits(config).max_decode_rows, 4 * width)
                    with (
                        patch.object(gr, "beam_graph_enabled", True),
                        patch.object(config.model_config, "max_model_len", 1024),
                    ):
                        service.check_and_update_gr_config(config)
                        config.model_config.max_model_len = 1025
                        with self.assertRaisesRegex(ValueError, "max-model-len <= 1024"):
                            service.check_and_update_gr_config(config)
                    for size in (2, 4):
                        request.items = tuple(SimpleNamespace(trie_id=0) for _ in range(size))
                        service.validate_gr_request(config, request)
            request.beam_params.dynamic_beam_widths = (4, 2, 3)
            request.beam_params.per_parent_beam_widths = (4, 2, 2)
            request.output_options.num_return_sequences = 3
            self.assertIsNone(service.validate_gr_request(config, request))
            with (
                patch.object(table, "max_top_k", 3),
                self.assertRaisesRegex(GRDeviceRequestError, "exceeds Catalog max_top_k"),
            ):
                service.validate_gr_request(config, request)
            with (
                patch.object(scheduler, "max_num_batched_tokens", 15),
                self.assertRaisesRegex(ValueError, "16 physical Decode rows"),
            ):
                service.check_and_update_gr_config(config)
            with (
                patch.object(scheduler, "max_num_seqs", 3),
                self.assertRaisesRegex(ValueError, "max_num_seqs >= 4"),
            ):
                service.check_and_update_gr_config(config)

    def test_engine_publishes_and_logs_effective_paged_decode(self) -> None:
        from vllm_gr.config import GRConfig
        from vllm_gr.engine import arg_utils
        from vllm_gr.platforms.mlu import platform

        service = platform.MLUGRPlatform()
        scenarios = (
            (4, [1, 4], False, True),
            (32, [1, 8], None, True),
            (128, [1, 4, 8], False, True),
            (4, [1], False, False),
            (32, [1], True, True),
            (None, None, None, False),
        )
        for width, batch_sizes, requested, effective in scenarios:
            with self.subTest(width=width, batch_sizes=batch_sizes, requested=requested):
                config = SimpleNamespace(
                    additional_config={"unrelated": 7},
                    use_v2_model_runner=True,
                    model_config=SimpleNamespace(
                        enforce_eager=True,
                        dtype="torch.bfloat16",
                        max_model_len=256 if width == 4 else 1024,
                        hf_config=SimpleNamespace(model_type="qwen3"),
                    ),
                    cache_config=SimpleNamespace(cache_dtype="auto"),
                    scheduler_config=SimpleNamespace(
                        max_num_batched_tokens=8192, max_num_seqs=8, async_scheduling=True
                    ),
                )
                options = {}
                payload = {"gr": options}
                if width is not None:
                    options.update(
                        beam_width=[width] * 3,
                        candidate_width=[width] * 3,
                        beam_batch_sizes=batch_sizes,
                        beam_graph_enabled=max(batch_sizes) > 1,
                        constraint_mode="none",
                        prefill_graph_enabled=False,
                        head_slice=0,
                    )
                    payload["attention-config"] = {"backend": "CUSTOM"}
                if requested is not None:
                    options["mlu_paged_decode"] = requested
                args = SimpleNamespace(additional_config={"vllm_gr": payload})
                with (
                    patch.object(arg_utils, "origin_create_engine_config", return_value=config),
                    patch.object(arg_utils, "get_current_gr_platform", return_value=service),
                    patch.object(arg_utils.logger, "info") as log,
                    patch(
                        "vllm_gr.v1.core.sched.mlu_scheduler.configure_gr_scheduler"
                    ) as configure_scheduler,
                ):
                    self.assertIs(arg_utils.create_engine_config(args), config)

                publication = config.additional_config["vllm_gr"]
                worker = SimpleNamespace(additional_config={"vllm_gr": publication})
                self.assertIs(
                    GRConfig.from_vllm_config(config).deployment.mlu_paged_decode, effective
                )
                self.assertIs(
                    GRConfig.from_vllm_config(worker).deployment.mlu_paged_decode, effective
                )
                log.assert_called_once()
                self.assertEqual(json.loads(log.call_args.args[1]), publication)
                self.assertEqual(config.additional_config["unrelated"], 7)
                self.assertIs(options.get("mlu_paged_decode"), requested)
                self.assertEqual(
                    config.additional_config["vllm_gr_limits"],
                    asdict(service.get_beam_limits(config)),
                )
                if width is None:
                    configure_scheduler.assert_not_called()
                else:
                    configure_scheduler.assert_called_once_with(config)

    def test_admit_only_explicit_unconstrained_mode_without_catalog(self) -> None:
        from vllm_gr.platforms.errors import GRDeviceRequestError
        from vllm_gr.platforms.mlu import platform

        service = platform.MLUGRPlatform()
        config = SimpleNamespace(
            use_v2_model_runner=True,
            model_config=SimpleNamespace(enforce_eager=True, dtype="torch.bfloat16"),
            cache_config=SimpleNamespace(cache_dtype="auto"),
            scheduler_config=SimpleNamespace(max_num_batched_tokens=256),
        )
        gr = SimpleNamespace(
            beam_max_width=4,
            beam_candidate_width=None,
            attention_backend=platform.GRAttentionBackend.CUSTOM,
            deployment=SimpleNamespace(
                beam_batch_sizes=(1,),
                result_width=None,
                prefill_graph_enabled=False,
                mlu_paged_decode=False,
                mlu_streaming_head=False,
                head_slice=0,
            ),
            beam_max_decode_steps=3,
            beam_worker_decision=True,
            beam_graph_enabled=False,
            beam_sid_stage_vocab=None,
            constraint=SimpleNamespace(mode=platform.ConstraintMode.NONE, table=None),
        )
        params = SimpleNamespace(beam_width=4, max_tokens=1, temperature=0.0)
        request = SimpleNamespace(
            items=(SimpleNamespace(trie_id=0),),
            beam_params=params,
            output_options=SimpleNamespace(num_return_sequences=4),
        )
        with (
            patch.object(platform.GRConfig, "from_vllm_config", return_value=gr),
            patch("vllm_gr.v1.core.sched.mlu_scheduler.configure_gr_scheduler"),
        ):
            self.assertTrue(service.supports_unconstrained)
            self.assertTrue(service.supports_dynamic_width)
            for value in (1e-50, 1e40):
                with (
                    patch.object(params, "temperature", value),
                    self.assertRaisesRegex(GRDeviceRequestError, "finite and nonzero in float32"),
                ):
                    service.validate_gr_request(config, request)
            for budget in (1, 2, 3, 7):
                with self.subTest(budget=budget), patch.object(gr, "beam_max_decode_steps", budget):
                    service.check_and_update_gr_config(config)
                    params.max_tokens = budget
                    service.validate_gr_request(config, request)
                    params.max_tokens = budget + 1
                    with self.assertRaisesRegex(
                        GRDeviceRequestError, "exceeds its Beam deployment"
                    ):
                        service.validate_gr_request(config, request)
            with (
                patch.object(gr, "constraint", None),
                self.assertRaisesRegex(ValueError, "requires an enabled canonical platform table"),
            ):
                service.check_and_update_gr_config(config)

    def test_admit_fp16_wide_beam_without_auto_paged_decode(self) -> None:
        import torch

        from vllm_gr.platforms.mlu import platform

        service = platform.MLUGRPlatform()
        config = SimpleNamespace(
            use_v2_model_runner=True,
            model_config=SimpleNamespace(
                enforce_eager=True,
                dtype=torch.float16,
                max_model_len=256,
                hf_config=SimpleNamespace(model_type="qwen3"),
            ),
            cache_config=SimpleNamespace(cache_dtype="float16"),
            scheduler_config=SimpleNamespace(max_num_batched_tokens=2048, max_num_seqs=2),
        )
        deployment = SimpleNamespace(
            beam_batch_sizes=(1, 2),
            beam_width=(platform.MAX_BEAM_WIDTH,),
            candidate_width=(platform.MAX_BEAM_WIDTH,),
            result_width=None,
            prefill_graph_enabled=False,
            mlu_paged_decode=False,
            mlu_streaming_head=False,
            head_slice=0,
        )
        gr = SimpleNamespace(
            beam_max_width=platform.MAX_BEAM_WIDTH,
            beam_candidate_width=None,
            attention_backend=platform.GRAttentionBackend.CUSTOM,
            deployment=deployment,
            beam_max_decode_steps=7,
            beam_worker_decision=True,
            beam_graph_enabled=False,
            beam_sid_stage_vocab=False,
            constraint=SimpleNamespace(mode=platform.ConstraintMode.NONE, table=None),
        )
        with (
            patch.object(platform.GRConfig, "from_vllm_config", return_value=gr),
            patch("vllm_gr.v1.core.sched.mlu_scheduler.configure_gr_scheduler") as scheduler,
        ):
            self.assertIsNone(service.check_and_update_gr_config(config))
            self.assertFalse(deployment.mlu_paged_decode)
            self.assertEqual(service.get_beam_limits(config).max_decode_rows, 2048)
            scheduler.assert_called_once_with(config)
            with (
                patch.object(config.cache_config, "cache_dtype", "bfloat16"),
                self.assertRaisesRegex(ValueError, "matching KV dtype"),
            ):
                service.check_and_update_gr_config(config)
            with (
                patch.object(deployment, "mlu_paged_decode", True),
                self.assertRaisesRegex(ValueError, "mlu_paged_decode requires"),
            ):
                service.check_and_update_gr_config(config)


@skipUnless(find_spec("vllm_mlu") is not None, "requires the Cambricon vLLM runtime")
class ModelRunnerTest(TestCase):
    def test_paged_workspace_reserves_only_automatic_kv_budget(self) -> None:
        from vllm_gr.v1.worker.mlu.worker import GRConfig, MLUGRWorker, MLUWorker

        worker = object.__new__(MLUGRWorker)
        worker.vllm_config = sentinel.config
        worker.device = sentinel.device
        worker.model_config = SimpleNamespace(max_model_len=256, dtype="torch.bfloat16")
        worker.cache_config = SimpleNamespace(kv_cache_memory_bytes=None)
        worker.available_kv_cache_memory_bytes = worker.block_memory = 10240
        worker.peak_memory = 2048
        worker.peak_activation_memory = 1024
        plans = {
            "layer": SimpleNamespace(block_size=16, page_size_bytes=128, dtype="torch.bfloat16")
        }
        gr = SimpleNamespace(
            beam_max_width=4,
            beam_max_decode_steps=3,
            deployment=SimpleNamespace(mlu_paged_decode=True, beam_batch_sizes=(1,)),
        )
        workspace = 32 * 128 + (5 + 16 + 8) * 4
        with (
            patch.object(GRConfig, "from_vllm_config", return_value=gr),
            patch.object(MLUWorker, "determine_available_memory", return_value=10240) as budget,
            patch.object(worker, "get_kv_cache_spec", return_value=plans) as spec,
            patch("vllm_gr.v1.worker.mlu.parent_kv.parent_kv_batch_sizes", return_value=()),
        ):
            self.assertEqual(worker.determine_available_memory(), 10240 - workspace)
            self.assertEqual(worker.available_kv_cache_memory_bytes, 10240 - workspace)
            self.assertEqual(worker.block_memory, 10240 - workspace)
            self.assertEqual(worker.peak_memory, 2048 + workspace)
            self.assertEqual(worker.peak_activation_memory, 1024 + workspace)
            spec.assert_called_once()

            budget.return_value = workspace
            with self.assertRaisesRegex(ValueError, "within the KV memory budget"):
                worker.determine_available_memory()

            spec.reset_mock()
            worker.cache_config.kv_cache_memory_bytes = 2048
            budget.return_value = 2048
            self.assertEqual(worker.determine_available_memory(), 2048)
            worker.cache_config.kv_cache_memory_bytes = None
            gr.deployment.mlu_paged_decode = False
            self.assertEqual(worker.determine_available_memory(), 2048)
            spec.assert_not_called()

    def test_automatic_kv_budget_reserves_all_atomic_beam_slots(self) -> None:
        from vllm_gr.v1.worker.mlu.worker import GRConfig, MLUGRWorker, MLUWorker

        worker = object.__new__(MLUGRWorker)
        worker.vllm_config = sentinel.config
        worker.device = sentinel.device
        worker.model_config = SimpleNamespace(
            max_model_len=32, dtype="torch.bfloat16", get_num_attention_heads=lambda _: 16
        )
        worker.parallel_config = sentinel.parallel_config
        worker.cache_config = SimpleNamespace(kv_cache_memory_bytes=None)
        worker.available_kv_cache_memory_bytes = worker.block_memory = 10240
        worker.peak_memory = 2048
        worker.peak_activation_memory = 1024
        plans = {
            "layer": SimpleNamespace(block_size=16, page_size_bytes=128, dtype="torch.bfloat16")
        }
        gr = SimpleNamespace(
            beam_max_width=4,
            beam_max_decode_steps=3,
            deployment=SimpleNamespace(mlu_paged_decode=True, beam_batch_sizes=(1, 2, 4)),
        )
        # Two cold scratch pages, four packed prefixes, 16 packed rows,
        # an active mask, and one offsets vector each for queries and KV.
        workspace = 2 * 128 + (4 * 32 + 16 * 34) * (128 // 16) + 16 + 2 * (16 + 1) * 4
        with (
            patch.object(GRConfig, "from_vllm_config", return_value=gr),
            patch.object(MLUWorker, "determine_available_memory", return_value=10240),
            patch.object(worker, "get_kv_cache_spec", return_value=plans) as spec,
            patch("vllm_gr.v1.worker.mlu.parent_kv.parent_kv_batch_sizes", return_value=()),
        ):
            self.assertEqual(worker.determine_available_memory(), 10240 - workspace)
            self.assertEqual(worker.available_kv_cache_memory_bytes, 10240 - workspace)
            self.assertEqual(worker.block_memory, 10240 - workspace)
            self.assertEqual(worker.peak_memory, 2048 + workspace)
            self.assertEqual(worker.peak_activation_memory, 1024 + workspace)
            spec.assert_called_once()

    def test_worker_exposes_graph_status(self) -> None:
        from vllm_gr.v1.worker.mlu.worker import MLUGRWorker

        worker = object.__new__(MLUGRWorker)
        worker.model_runner = Mock()
        worker.model_runner.gr_graph_status.return_value = {
            "parent_kv": {"replays_by_depth": {"1": 2, "2": 2}}
        }
        self.assertIs(worker.gr_graph_status(), worker.model_runner.gr_graph_status.return_value)
        worker.model_runner.gr_graph_status.assert_called_once_with()

    def test_parent_kv_reserves_automatic_budget_for_native_b1(self) -> None:
        import torch

        from vllm_gr.v1.worker.mlu import parent_kv
        from vllm_gr.v1.worker.mlu.native_decode import MLUNativeBeamDecode
        from vllm_gr.v1.worker.mlu.worker import GRConfig, MLUGRWorker, MLUWorker

        available = 200_000
        worker = object.__new__(MLUGRWorker)
        worker.vllm_config = sentinel.config
        worker.model_config = SimpleNamespace(max_model_len=1040, dtype=torch.bfloat16)
        worker.model_runner = SimpleNamespace()
        worker.device = sentinel.device
        worker.cache_config = SimpleNamespace(kv_cache_memory_bytes=None, block_size=16)
        worker.available_kv_cache_memory_bytes = worker.block_memory = available
        worker.peak_memory = worker.peak_activation_memory = 0
        specs = {"layer": SimpleNamespace(block_size=16, page_size_bytes=128, dtype=torch.bfloat16)}
        gr = SimpleNamespace(
            beam_max_width=128,
            beam_max_decode_steps=3,
            deployment=SimpleNamespace(mlu_paged_decode=False, beam_batch_sizes=(1,)),
        )
        with (
            patch.object(GRConfig, "from_vllm_config", return_value=gr),
            patch.object(MLUWorker, "determine_available_memory", return_value=available) as budget,
            patch.object(worker, "get_kv_cache_spec", return_value=specs),
            patch.object(parent_kv, "parent_kv_batch_sizes", return_value=(1,)),
        ):
            for width in (4, 64, 128, 256, 512):
                with self.subTest(width=width):
                    gr.beam_max_width = width
                    native_bytes = (
                        MLUNativeBeamDecode.estimate_device_bytes(specs, 1040) if width != 4 else 0
                    )
                    parent_bytes = parent_kv.MLUParentKVPool.estimate_device_bytes(
                        specs, (1,), width=width, max_model_len=1040
                    )
                    budget.return_value = available
                    self.assertEqual(
                        worker.determine_available_memory(), available - native_bytes - parent_bytes
                    )
                    self.assertTrue(worker.model_runner._gr_parent_kv_budget_available)
                    budget.return_value = native_bytes + parent_bytes + 66 * 128
                    self.assertEqual(worker.determine_available_memory(), parent_bytes + 66 * 128)
                    self.assertFalse(worker.model_runner._gr_parent_kv_budget_available)
                    budget.return_value = native_bytes + parent_bytes + 67 * 128
                    self.assertEqual(worker.determine_available_memory(), 67 * 128)
                    self.assertTrue(worker.model_runner._gr_parent_kv_budget_available)

    def test_prefill_graph_restores_forward_after_an_exception(self) -> None:
        import torch

        from vllm_gr.v1.worker.mlu.prefill_graph import MLUBeamPrefillGraph

        graph = object.__new__(MLUBeamPrefillGraph)
        model = torch.nn.Identity()
        original = model.forward
        with (
            patch.object(graph, "_run", return_value=sentinel.hidden) as apply,
            self.assertRaisesRegex(RuntimeError, "simulated native failure"),
            graph.wrap(model),
        ):
            self.assertIs(model(input=sentinel.tokens), sentinel.hidden)
            apply.assert_called_once_with(original, {"input": sentinel.tokens})
            raise RuntimeError("simulated native failure")
        self.assertEqual(model.forward, original)

    def test_gr_prefill_stages_token_array_as_native_list(self) -> None:
        import numpy as np
        import torch

        from vllm_gr.v1.worker.mlu.model_runner import MLUGRModelRunner

        runner = object.__new__(MLUGRModelRunner)
        runner._gr_owner = SimpleNamespace(
            last_stage=SimpleNamespace(request_ids=("gr",)),
            state=SimpleNamespace(beam_width=4),
        )
        runner.model = SimpleNamespace(compute_logits=lambda hidden: hidden + 1)
        prefill = np.array([11, 27], dtype=np.int64)
        request = SimpleNamespace(prefill_token_ids=prefill)
        scheduled = SimpleNamespace(scheduled_new_reqs=[request])
        batch = SimpleNamespace(req_ids=["gr"], logits_indices=torch.tensor([1]))

        def native_prefill(worker, output):
            self.assertIs(worker, runner)
            self.assertIs(output, scheduled)
            ids = output.scheduled_new_reqs[0].prefill_token_ids
            self.assertTrue(ids)
            self.assertEqual(ids, [11, 27])
            self.assertTrue(all(type(token) is int for token in ids))
            worker.execute_model_state = SimpleNamespace(
                input_batch=batch, hidden_states=torch.tensor([[0, 1], [2, 3]])
            )

        with patch.object(runner, "postprocess_num_computed_tokens") as postprocess:
            torch.testing.assert_close(
                runner._prefill_logits(scheduled, native_prefill), torch.tensor([[3, 4]])
            )
            postprocess.assert_called_once_with(batch)
        self.assertIsNone(runner.execute_model_state)
        self.assertEqual(prefill.tolist(), [11, 27])

    def test_gr_prefill_projects_ragged_batch_in_caller_order(self) -> None:
        import torch

        from vllm_gr.v1.worker.mlu.model_runner import MLUGRModelRunner

        runner = object.__new__(MLUGRModelRunner)
        request_ids = ("first", "second", "third", "fourth")
        runner._gr_owner = SimpleNamespace(
            last_stage=SimpleNamespace(request_ids=request_ids),
            state=SimpleNamespace(beam_width=4),
        )
        runner.model = SimpleNamespace(compute_logits=lambda hidden: hidden + 1)
        scheduled = SimpleNamespace(
            scheduled_new_reqs=[
                SimpleNamespace(req_id=request_id, prefill_token_ids=list(range(length)))
                for request_id, length in zip(request_ids, (2, 4, 1, 3), strict=True)
            ]
        )
        native = SimpleNamespace(
            req_ids=["second", "fourth", "first", "third"],
            logits_indices=torch.tensor([3, 6, 8, 9]),
        )
        hidden = torch.arange(20).view(10, 2)

        def native_prefill(worker, output):
            self.assertIs(worker, runner)
            self.assertIs(output, scheduled)
            worker.execute_model_state = SimpleNamespace(input_batch=native, hidden_states=hidden)

        with patch.object(runner, "postprocess_num_computed_tokens") as postprocess:
            torch.testing.assert_close(
                runner._prefill_logits(scheduled, native_prefill), hidden[[8, 3, 9, 6]] + 1
            )
            postprocess.assert_called_once_with(native)
        self.assertIsNone(runner.execute_model_state)

    def test_gr_prefill_projects_native_final_row_for_cached_b1(self) -> None:
        import torch

        from vllm_gr.v1.worker.mlu.model_runner import MLUGRModelRunner
        from vllm_gr.v1.worker.mlu.native_decode import MLUNativeBeamDecode

        runner = object.__new__(MLUGRModelRunner)
        prompt = torch.arange(18, dtype=torch.int32)
        prefixes = torch.empty((1, 0), dtype=torch.int32)
        runner._gr_owner = SimpleNamespace(
            last_stage=SimpleNamespace(request_ids=("cached",)),
            state=SimpleNamespace(beam_width=128, active_prefixes=prefixes),
            native_prompts=(prompt,),
        )
        runner.model = SimpleNamespace(compute_logits=lambda hidden: hidden + 1)
        runner.vllm_config = SimpleNamespace(
            cache_config=SimpleNamespace(enable_prefix_caching=True)
        )
        runner._gr_parent_kv = SimpleNamespace(uses_grouped_prompt_attention=True)
        runner._parent_kv_admits = Mock(return_value=True)
        pool = Mock(spec=MLUNativeBeamDecode)
        pool.score.return_value = torch.tensor([[8, 9]])
        runner._gr_attention_execution = pool
        scheduled = SimpleNamespace(
            scheduled_new_reqs=[
                SimpleNamespace(
                    req_id="cached", prefill_token_ids=prompt.tolist(), num_computed_tokens=16
                )
            ]
        )
        batch = SimpleNamespace(req_ids=["cached"], logits_indices=torch.tensor([1]))

        def native_prefill(worker, _output):
            worker.execute_model_state = SimpleNamespace(
                input_batch=batch, hidden_states=torch.tensor([[0, 1], [2, 3]])
            )

        with patch.object(runner, "postprocess_num_computed_tokens") as postprocess:
            torch.testing.assert_close(
                runner._prefill_logits(scheduled, native_prefill), torch.tensor([[3, 4]])
            )
            postprocess.assert_called_once_with(batch)
        pool.score.assert_not_called()
        self.assertIsNone(runner.execute_model_state)

        runner._parent_kv_admits.return_value = False
        with patch.object(runner, "postprocess_num_computed_tokens"):
            torch.testing.assert_close(
                runner._prefill_logits(scheduled, native_prefill), pool.score.return_value
            )
        pool.score.assert_called_once_with(runner, prompt, prefixes, 1)

    def test_gr_prefill_projects_admitted_native_batch_in_caller_order(self) -> None:
        import torch

        from vllm_gr.v1.worker.mlu.model_runner import MLUGRModelRunner
        from vllm_gr.v1.worker.mlu.native_decode import MLUBatchedNativeBeamDecode

        request_ids = ("first", "second", "third", "fourth")
        prompt_lengths = (17, 33, 19, 21)
        for width, prefix_cache, cached, native_indices in (
            (4, False, (0, 0, 0, 0), (32, 53, 70, 89)),
            (4, True, (0, 0, 0, 0), (32, 53, 70, 89)),
            (32, True, (16, 32, 16, 16), (0, 5, 6, 9)),
            (128, True, (0, 32, 16, 0), (0, 21, 38, 41)),
            (64, False, (0, 0, 0, 0), (32, 53, 70, 89)),
            (128, False, (0, 0, 0, 0), (32, 53, 70, 89)),
            (256, False, (0, 0, 0, 0), (32, 53, 70, 89)),
            (512, True, (0, 32, 16, 0), (0, 21, 38, 41)),
        ):
            with self.subTest(width=width, prefix_cache=prefix_cache, cached=cached):
                runner = object.__new__(MLUGRModelRunner)
                runner.vllm_config = SimpleNamespace(
                    cache_config=SimpleNamespace(enable_prefix_caching=prefix_cache)
                )
                expected_rows = [native_indices[index] for index in (2, 0, 3, 1)]
                prompts = tuple(
                    torch.full((length,), i, dtype=torch.int32)
                    for i, length in enumerate(prompt_lengths)
                )
                runner._gr_owner = SimpleNamespace(
                    last_stage=SimpleNamespace(request_ids=request_ids),
                    native_prompts=prompts,
                    state=SimpleNamespace(
                        beam_width=width,
                        batch_prefixes=torch.empty((4, 1, 0), dtype=torch.int32),
                    ),
                )
                runner._gr_parent_kv = SimpleNamespace(uses_grouped_prompt_attention=prefix_cache)
                runner.model = SimpleNamespace(
                    compute_logits=Mock(side_effect=lambda rows: rows + 1)
                )
                runner._parent_kv_admits = Mock(return_value=True)
                pool = Mock(spec=MLUBatchedNativeBeamDecode)
                pool.score.side_effect = lambda _runner, prompt, *_: prompt[-1:].expand(1, 2)
                runner._gr_attention_execution = pool
                scheduled = SimpleNamespace(
                    scheduled_new_reqs=[
                        SimpleNamespace(
                            req_id=request_id,
                            prefill_token_ids=prompt.tolist(),
                            num_computed_tokens=count,
                        )
                        for request_id, prompt, count in zip(
                            request_ids, prompts, cached, strict=True
                        )
                    ]
                )
                native_batch = SimpleNamespace(
                    req_ids=["second", "fourth", "first", "third"],
                    logits_indices=torch.tensor(native_indices),
                )
                hidden = torch.arange(2 * (native_indices[-1] + 1)).view(-1, 2)

                def native_prefill(worker, output):
                    self.assertIs(worker, runner)
                    self.assertIs(output, scheduled)
                    worker.execute_model_state = SimpleNamespace(
                        input_batch=native_batch, hidden_states=hidden
                    )

                with patch.object(runner, "postprocess_num_computed_tokens") as postprocess:
                    torch.testing.assert_close(
                        runner._prefill_logits(scheduled, native_prefill),
                        hidden[expected_rows] + 1,
                    )
                    postprocess.assert_called_once_with(native_batch)
                pool.score.assert_not_called()
                self.assertIsNone(runner.execute_model_state)
                runner.model.compute_logits.assert_called_once()

                if width == 128 and not prefix_cache:
                    runner._parent_kv_admits.return_value = False
                    runner.model.compute_logits.reset_mock()
                    with patch.object(runner, "postprocess_num_computed_tokens") as postprocess:
                        torch.testing.assert_close(
                            runner._prefill_logits(scheduled, native_prefill),
                            torch.arange(4, dtype=torch.int32)[:, None].expand(4, 2),
                        )
                        postprocess.assert_called_once_with(native_batch)
                    runner.model.compute_logits.assert_not_called()
                    self.assertEqual(pool.score.call_count, 4)
                    for call, prompt in zip(pool.score.call_args_list, prompts, strict=True):
                        self.assertIs(call.args[1], prompt)
                    runner._parent_kv_admits.return_value = True

                runner._gr_parent_kv.uses_grouped_prompt_attention = False
                for width, opt_in in ((4, False), (32, False), (32, True)):
                    runner._gr_owner.state.beam_width = width
                    runner._gr_loaded_config = SimpleNamespace(
                        deployment=SimpleNamespace(mlu_grouped_w32_decode=opt_in)
                    )
                    runner.model.compute_logits.reset_mock()
                    pool.score.reset_mock()
                    reuse_prefill = not prefix_cache and (width == 4 or opt_in)
                    expected = (
                        hidden[expected_rows] + 1
                        if reuse_prefill
                        else torch.arange(4, dtype=torch.int32)[:, None].expand(4, 2)
                    )
                    with patch.object(runner, "postprocess_num_computed_tokens"):
                        torch.testing.assert_close(
                            runner._prefill_logits(scheduled, native_prefill), expected
                        )
                    self.assertEqual(pool.score.call_count, 0 if reuse_prefill else 4)
                    self.assertEqual(runner.model.compute_logits.call_count, int(reuse_prefill))

    def test_stock_qwen_catalog_window_applies_on_native_fallback(self) -> None:
        from contextlib import contextmanager

        from vllm_gr.v1.worker.mlu import model_runner

        runner = object.__new__(model_runner.MLUGRModelRunner)
        runner._gr_align_catalog_vocab_window = True
        runner._gr_parent_kv = None
        backend = Mock(spec=model_runner.MLUConstraintBackend)
        events = []

        @contextmanager
        def scoring_window():
            events.append("enter")
            yield
            events.append("exit")

        backend.use_catalog_vocab_window.side_effect = scoring_window

        def advance(*_args, **_kwargs):
            events.append("score")

        runner._gr_owner = SimpleNamespace(
            terminal=False,
            parent_kv=None,
            logits=sentinel.logits,
            state=SimpleNamespace(advance=Mock(side_effect=advance)),
            last_stage=SimpleNamespace(kind=model_runner.GRStageKind.PREFILL, is_last_stage=False),
        )
        with (
            patch.object(model_runner, "current_backend", return_value=backend),
            patch.object(
                model_runner.BeamBatchExecutionView,
                "from_stage_metadata",
                return_value=sentinel.execution,
            ),
            patch.object(model_runner, "_stage_output", return_value=sentinel.output),
        ):
            self.assertIs(runner.sample_gr_stage(), sentinel.output)
        self.assertEqual(events, ["enter", "score", "exit"])

    def test_cached_parent_kv_rebinds_only_changed_prompt_pages(self) -> None:
        import torch

        from vllm_gr.v1.worker.mlu import model_runner

        lengths = (17, 16, 33, 8)
        initial_pages = ((11, 12), (21,), (31, 32, 33), (41,))
        for changed in (False, True):
            with self.subTest(changed=changed):
                runner = object.__new__(model_runner.MLUGRModelRunner)
                runner.device = torch.device("cpu")
                runner.vllm_config = SimpleNamespace(
                    cache_config=SimpleNamespace(enable_prefix_caching=True)
                )
                runner.kv_cache_config = SimpleNamespace(
                    kv_cache_groups=[SimpleNamespace(kv_cache_spec=SimpleNamespace(block_size=16))]
                )
                runner.model = Mock(
                    side_effect=lambda *, input_ids, positions: input_ids + positions
                )
                runner.model.compute_logits.side_effect = lambda hidden: hidden
                runner._parent_kv_admits = Mock(return_value=True)
                session = Mock(spec=model_runner.MLUGroupedParentKVSession)
                session.positions.side_effect = lambda depth: torch.full((4,), depth)
                events = []

                def decode_context(depth, _parents, _active):
                    events.append(depth)
                    return nullcontext()

                session.decode.side_effect = decode_context
                session.bind_prefix_blocks.side_effect = lambda _blocks: events.append("rebind")
                pool = Mock()
                pool.begin.return_value = session
                runner._gr_parent_kv = pool
                stage = SimpleNamespace(
                    num_prompt_tokens_by_request=lengths,
                    kv_blocks=tuple((*row, 90) for row in initial_pages),
                )
                owner = SimpleNamespace(
                    last_stage=stage,
                    state=SimpleNamespace(
                        input_ids=torch.arange(4),
                        parent_ids=torch.zeros(4, dtype=torch.int32),
                        active_mask=torch.ones(4, dtype=torch.bool),
                        active_counts=(1,) * 4,
                    ),
                    parent_kv=None,
                    parent_prompt_pages=None,
                    prompt_blocks=None,
                )
                current_pages = ((11, 55), *initial_pages[1:]) if changed else initial_pages

                with (
                    patch.object(model_runner, "set_forward_context", return_value=nullcontext()),
                    patch.object(
                        model_runner, "set_sp_forward_context", return_value=nullcontext()
                    ),
                ):
                    torch.testing.assert_close(
                        runner._decode_parent_kv(owner, 1), torch.arange(4) + 1
                    )
                    self.assertIs(owner.parent_kv, session)
                    self.assertEqual(owner.parent_prompt_pages, initial_pages)
                    stage.kv_blocks = tuple((*row, 91) for row in current_pages)
                    torch.testing.assert_close(
                        runner._decode_parent_kv(owner, 2), torch.arange(4) + 2
                    )

                self.assertEqual(pool.begin.call_count, 1)
                blocks, prompt_lengths = pool.begin.call_args.args
                self.assertEqual(tuple(tuple(row.tolist()) for row in blocks), initial_pages)
                self.assertEqual(prompt_lengths, lengths)
                self.assertIsNone(owner.parent_kv)
                if changed:
                    self.assertEqual(session.bind_prefix_blocks.call_count, 1)
                    (blocks,) = session.bind_prefix_blocks.call_args.args
                    self.assertEqual(tuple(tuple(row.tolist()) for row in blocks), current_pages)
                    self.assertEqual(events, [1, "rebind", 2])
                else:
                    session.bind_prefix_blocks.assert_not_called()
                    self.assertEqual(events, [1, 2])

    def test_native_replay_keeps_fp16_dtype_and_ragged_request_order(self) -> None:
        import torch

        from vllm_gr.v1.worker.mlu import model_runner, native_decode

        runner = object.__new__(model_runner.MLUGRModelRunner)
        runner.dtype = torch.float16
        runner.vocab_size = 2
        runner.device = torch.device("cpu")
        cache = torch.zeros((1, 2, 16, 8), dtype=runner.dtype)
        native = native_decode.MLUNativeBeamDecode(
            {"attn": SimpleNamespace(kv_cache=cache)}, block_size=16, max_length=64
        )
        runner._gr_attention_execution = native

        inputs = []

        def model(*, input_ids, positions):
            self.assertEqual(input_ids.numel(), positions.numel())
            inputs.append(input_ids.tolist())
            return input_ids[:, None]

        runner.model = Mock(side_effect=model)
        runner.model.compute_logits.side_effect = lambda hidden: hidden.expand(-1, 2).half()
        state = SimpleNamespace(
            batch_size=2,
            beam_width=8,
            batch_prefixes=torch.zeros((2, 8, 4), dtype=torch.int32),
            active_counts=(2, 1),
        )
        state.batch_prefixes[0, 0] = torch.tensor([1, 2, 3, 4])
        state.batch_prefixes[0, 1] = torch.tensor([1, 2, 3, 5])
        state.batch_prefixes[1, 0] = torch.tensor([2, 3, 4, 6])
        owner = SimpleNamespace(
            last_stage=SimpleNamespace(kind=model_runner.GRStageKind.DECODE, decode_step=3),
            state=state,
            native_prompts=(torch.tensor([7, 8]), torch.tensor([9, 10, 11])),
        )
        with patch.object(
            native,
            "_cold_prefill",
            side_effect=lambda _, length, **__: nullcontext(torch.arange(length)),
        ):
            actual = runner._decode_logits(owner)
        self.assertEqual(
            inputs,
            [[7, 8, 1, 2, 3, 4], [7, 8, 1, 2, 3, 5], [9, 10, 11, 2, 3, 4, 6]],
        )
        expected = torch.zeros((16, 2), dtype=torch.float16)
        expected[[0, 1, 8]] = torch.tensor([[4, 4], [5, 5], [6, 6]], dtype=torch.float16)
        torch.testing.assert_close(actual, expected)

    def test_incremental_decode_streams_physical_head_rows_or_falls_back(self) -> None:
        import torch

        from vllm_gr.constraints.backend import ConstraintOutput
        from vllm_gr.v1.worker.mlu import model_runner

        for result_ready in (True, False):
            with self.subTest(result_ready=result_ready):
                runner = object.__new__(model_runner.MLUGRModelRunner)
                runner.vllm_config = SimpleNamespace(
                    cache_config=SimpleNamespace(enable_prefix_caching=False)
                )
                hidden = torch.arange(12, dtype=torch.bfloat16).reshape(4, 3)
                runner.model = Mock(return_value=hidden)
                native_logits = torch.ones((4, 5), dtype=torch.bfloat16)
                runner.model.compute_logits.return_value = native_logits
                runner._gr_parent_kv = Mock()
                session = Mock()
                positions = torch.full((4,), 2)
                session.positions.return_value = positions
                session.decode.return_value = nullcontext()
                owner = SimpleNamespace(
                    last_stage=SimpleNamespace(),
                    parent_kv=session,
                    state=SimpleNamespace(
                        input_ids=torch.arange(4),
                        parent_ids=torch.arange(4),
                        active_mask=torch.ones(4, dtype=torch.bool),
                        active_counts=(4,),
                    ),
                )
                candidates = ConstraintOutput(
                    torch.zeros((4, 2), dtype=torch.int32),
                    torch.zeros((4, 2)),
                    torch.ones((4, 2), dtype=torch.bool),
                )
                compact = model_runner.CompactBeamScores(
                    candidates, torch.zeros(4, dtype=torch.bool)
                )
                scorer = Mock(projected_rows=4, max_tile_columns=5)
                scorer.score_all.return_value = compact if result_ready else None
                runner._streaming_projection = Mock(return_value=scorer)

                with (
                    patch.object(model_runner, "set_forward_context", return_value=nullcontext()),
                    patch.object(
                        model_runner, "set_sp_forward_context", return_value=nullcontext()
                    ),
                ):
                    result = runner._decode_parent_kv(owner, 2)
                self.assertIs(result, compact if result_ready else native_logits)
                self.assertIsNone(owner.parent_kv)
                self.assertEqual(runner._gr_parent_kv_forwards, 1)
                self.assertEqual(runner._gr_parent_kv_rows, 4)
                runner.model.assert_called_once_with(
                    input_ids=owner.state.input_ids, positions=positions
                )
                scorer.score_all.assert_called_once_with(hidden)
                if result_ready:
                    runner.model.compute_logits.assert_not_called()
                    self.assertEqual(runner._gr_streaming_head_projected_rows, 4)
                else:
                    runner.model.compute_logits.assert_called_once_with(hidden)
                    self.assertEqual(runner._gr_streaming_head_fallbacks, 1)

    def test_wide_decode_restores_native_kv_on_model_failure(self) -> None:
        from contextlib import nullcontext

        import torch

        from vllm_gr.v1.worker.mlu import native_decode

        native_cache = torch.full((4, 2, 16, 8), 5, dtype=torch.bfloat16)
        layer = SimpleNamespace(kv_cache=native_cache)
        replay = native_decode.MLUNativeBeamDecode({"attn": layer}, 16, 32)
        prompt = torch.arange(16, dtype=torch.int32)
        prefixes = torch.tensor([[23]], dtype=torch.int32)

        def fail_model(*, input_ids, positions):
            self.assertIsNot(layer.kv_cache, native_cache)
            layer.kv_cache.zero_()
            self.assertEqual(input_ids.tolist(), [*range(16), 23])
            self.assertEqual(positions.tolist(), list(range(17)))
            raise RuntimeError("test forward failure")

        runner = SimpleNamespace(
            attn_groups=sentinel.groups,
            kv_cache_config=sentinel.kv_cache_config,
            vllm_config=sentinel.vllm_config,
            device=torch.device("cpu"),
            vocab_size=32,
            dtype=torch.bfloat16,
            model=fail_model,
            _gr_decode_graph=None,
        )
        with (
            patch.object(native_decode, "build_attn_metadata") as build,
            patch.object(
                native_decode, "set_forward_context", side_effect=lambda *a, **k: nullcontext()
            ),
            patch.object(
                native_decode, "set_sp_forward_context", side_effect=lambda *a, **k: nullcontext()
            ),
            self.assertRaisesRegex(RuntimeError, "test forward failure"),
        ):
            replay.score(runner, prompt, prefixes, 32)

        self.assertIs(build.call_args.kwargs["infer_mode"], native_decode.MLUInferMode.PREFILL_ONLY)
        self.assertIs(layer.kv_cache, native_cache)
        torch.testing.assert_close(layer.kv_cache, torch.full_like(native_cache, 5))

    def test_wide_paged_scoring_replays_single_branches_and_long_spans(self) -> None:
        import torch

        from vllm_gr.v1.worker.mlu import native_decode

        replay = object.__new__(native_decode.MLUWidePagedBeamDecode)
        with patch.object(native_decode.MLUNativeBeamDecode, "score", autospec=True) as native:
            for heads, prompt_length, rows in ((16, 17, 1), (16, 510, 32), (32, 159, 32)):
                replay._packed_score_limit = native_decode._packed_score_limit(heads, 8, 128)
                prompt = torch.empty(prompt_length, dtype=torch.int32)
                prefixes = torch.empty((rows, 2), dtype=torch.int32)
                self.assertIs(
                    replay.score(sentinel.runner, prompt, prefixes, 32), native.return_value
                )
                native.assert_called_once_with(replay, sentinel.runner, prompt, prefixes, 32)
                native.reset_mock()

    def test_long_shared_tail_qualifies_the_eager_bfloat16_onerec_geometry(self) -> None:
        import torch

        from vllm_gr.v1.worker.mlu.native_decode import supports_long_shared_tail

        hf = SimpleNamespace(
            model_type="qwen3",
            hidden_size=2048,
            num_hidden_layers=28,
            num_attention_heads=16,
            num_key_value_heads=8,
            head_dim=128,
        )
        model = SimpleNamespace(
            max_model_len=1040, hf_config=hf, dtype=torch.bfloat16, quantization=None
        )
        cache = SimpleNamespace(cache_dtype="bfloat16")
        config = SimpleNamespace(
            model_config=model,
            cache_config=cache,
            lora_config=None,
            parallel_config=SimpleNamespace(tensor_parallel_size=1, pipeline_parallel_size=1),
        )
        gr = SimpleNamespace(
            beam_max_width=128,
            beam_graph_enabled=False,
            deployment=SimpleNamespace(mlu_paged_decode=True, mlu_streaming_head=False),
        )
        with patch.object(torch.mlu, "get_device_name", return_value="MLU580-X6") as device_name:
            self.assertTrue(supports_long_shared_tail(gr, config, 16, sentinel.device))
            self.assertFalse(supports_long_shared_tail(gr, config, 64, sentinel.device))
            for obj, field, value in (
                (cache, "cache_dtype", "fp8_e4m3"),
                (gr, "beam_graph_enabled", True),
                (gr, "beam_max_width", 32),
                (gr.deployment, "mlu_streaming_head", True),
                (model, "max_model_len", 1024),
                (hf, "hidden_size", 1024),
            ):
                with self.subTest(field=field), patch.object(obj, field, value):
                    self.assertFalse(supports_long_shared_tail(gr, config, 16, sentinel.device))
            device_name.return_value = "MLU370-X8"
            self.assertFalse(supports_long_shared_tail(gr, config, 16, sentinel.device))

    def test_parent_kv_auto_admits_native_b1_and_keeps_native_fallback(self) -> None:
        import torch

        from vllm_gr.config import ConstraintMode
        from vllm_gr.v1.worker.mlu.parent_kv import _mlu_ops, parent_kv_batch_sizes

        model = SimpleNamespace(
            max_model_len=1040,
            dtype=torch.bfloat16,
            quantization=None,
            enforce_eager=True,
            hf_config=SimpleNamespace(
                model_type="qwen3",
                hidden_size=2048,
                num_hidden_layers=28,
                num_attention_heads=16,
                num_key_value_heads=8,
                head_dim=128,
                vocab_size=176384,
            ),
        )
        deployment = SimpleNamespace(
            beam_width=None,
            candidate_width=None,
            beam_batch_sizes=(1,),
            prefill_graph_enabled=False,
            mlu_paged_decode=False,
            mlu_streaming_head=False,
            mlu_split_long_prefix=False,
        )
        config = SimpleNamespace(
            model_config=model,
            cache_config=SimpleNamespace(cache_dtype="bfloat16", enable_prefix_caching=False),
            scheduler_config=SimpleNamespace(enable_chunked_prefill=False),
            parallel_config=SimpleNamespace(tensor_parallel_size=1, pipeline_parallel_size=1),
            lora_config=None,
        )
        gr = SimpleNamespace(
            beam_max_width=128,
            beam_max_decode_steps=3,
            beam_graph_enabled=False,
            deployment=deployment,
            constraint=SimpleNamespace(mode=ConstraintMode.TABLE),
        )
        with patch.object(torch.mlu, "get_device_name", return_value="MLU580-X6"):
            self.assertEqual(parent_kv_batch_sizes(gr, config, 16, sentinel.device), (1,))
            with patch.object(deployment, "mlu_streaming_head", True):
                self.assertEqual(parent_kv_batch_sizes(gr, config, 16, sentinel.device), (1,))
            with patch.object(deployment, "beam_batch_sizes", (1, 2, 4, 8)):
                self.assertEqual(parent_kv_batch_sizes(gr, config, 16, sentinel.device), ())
                with patch.object(deployment, "mlu_paged_decode", True):
                    self.assertEqual(
                        parent_kv_batch_sizes(gr, config, 16, sentinel.device), (1, 4, 8)
                    )
            with patch.object(config.cache_config, "enable_prefix_caching", True):
                with patch.object(_mlu_ops, "flash_attention", None, create=True):
                    self.assertEqual(parent_kv_batch_sizes(gr, config, 16, sentinel.device), ())
                with patch.object(_mlu_ops, "flash_attention", Mock(), create=True):
                    self.assertEqual(parent_kv_batch_sizes(gr, config, 16, sentinel.device), (1,))
                    with (
                        patch.object(deployment, "beam_batch_sizes", (1, 2, 4, 8)),
                        patch.object(deployment, "mlu_paged_decode", True),
                    ):
                        self.assertEqual(
                            parent_kv_batch_sizes(gr, config, 16, sentinel.device), (1, 4, 8)
                        )
                    for width in (4, 32, 128):
                        with (
                            self.subTest(width=width),
                            patch.object(gr, "beam_max_width", width),
                            patch.object(gr, "beam_graph_enabled", True),
                            patch.object(deployment, "prefill_graph_enabled", True),
                        ):
                            self.assertEqual(
                                parent_kv_batch_sizes(gr, config, 16, sentinel.device), (1,)
                            )
                    with patch.object(gr, "beam_max_width", 16):
                        self.assertEqual(parent_kv_batch_sizes(gr, config, 16, sentinel.device), ())
                    with patch.object(model.hf_config, "vocab_size", 151936):
                        self.assertEqual(parent_kv_batch_sizes(gr, config, 16, sentinel.device), ())

            for width in (64, 256, 512):
                with (
                    self.subTest(width=width),
                    patch.object(gr, "beam_max_width", width),
                    patch.object(deployment, "beam_batch_sizes", (1, 4, 8)),
                    patch.object(_mlu_ops, "single_query_cached_kv_attn", None, create=True),
                ):
                    plan = (min(width, 256), width, width)
                    with (
                        patch.object(deployment, "beam_width", plan),
                        patch.object(deployment, "candidate_width", (min(width, 256),) * 3),
                        patch.object(_mlu_ops, "flash_attention", Mock(), create=True),
                    ):
                        self.assertEqual(
                            parent_kv_batch_sizes(gr, config, 16, sentinel.device), (1, 4, 8)
                        )
                        with patch.object(model, "dtype", torch.float16):
                            self.assertEqual(
                                parent_kv_batch_sizes(gr, config, 16, sentinel.device), ()
                            )
                    with patch.object(_mlu_ops, "flash_attention", None, create=True):
                        self.assertEqual(parent_kv_batch_sizes(gr, config, 16, sentinel.device), ())

    def test_stock_qwen3_parent_kv_automatically_admits_supported_profile(self) -> None:
        import torch

        from vllm_gr.config import ConstraintMode
        from vllm_gr.v1.worker.mlu.parent_kv import _mlu_ops, parent_kv_batch_sizes

        hf = SimpleNamespace(
            model_type="qwen3",
            hidden_size=1024,
            num_hidden_layers=28,
            num_attention_heads=16,
            num_key_value_heads=8,
            head_dim=128,
            vocab_size=151936,
        )
        model = SimpleNamespace(
            max_model_len=1024,
            dtype=torch.bfloat16,
            quantization=None,
            enforce_eager=True,
            hf_config=hf,
        )
        deployment = SimpleNamespace(
            beam_width=(128, 128, 128),
            candidate_width=(128, 128, 128),
            beam_batch_sizes=(1, 4, 8),
            prefill_graph_enabled=False,
            mlu_paged_decode=True,
            mlu_streaming_head=False,
            mlu_split_long_prefix=False,
        )
        config = SimpleNamespace(
            model_config=model,
            cache_config=SimpleNamespace(cache_dtype="auto", enable_prefix_caching=False),
            scheduler_config=SimpleNamespace(enable_chunked_prefill=False),
            parallel_config=SimpleNamespace(tensor_parallel_size=1, pipeline_parallel_size=1),
            lora_config=None,
        )
        gr = SimpleNamespace(
            beam_max_width=128,
            beam_max_decode_steps=3,
            beam_graph_enabled=False,
            deployment=deployment,
            constraint=SimpleNamespace(mode=ConstraintMode.TABLE),
        )
        with (
            patch.object(torch.mlu, "get_device_name", return_value="MLU580-X6") as device,
            patch.object(_mlu_ops, "flash_attention", Mock(), create=True),
            patch.object(_mlu_ops, "single_query_cached_kv_attn", Mock(), create=True),
        ):
            for width in (64, 128, 256, 512):
                first = min(width, 256)
                with (
                    self.subTest(width=width),
                    patch.object(gr, "beam_max_width", width),
                    patch.object(deployment, "beam_width", (first, width, width)),
                    patch.object(deployment, "candidate_width", (first,) * 3),
                    patch.object(deployment, "beam_batch_sizes", (1, 2, 4, 8)),
                ):
                    self.assertEqual(
                        parent_kv_batch_sizes(gr, config, 16, sentinel.device), (1, 4, 8)
                    )
                    self.assertEqual(parent_kv_batch_sizes(gr, config, 32, sentinel.device), ())
            for obj, field, value in (
                (gr, "beam_max_width", 32),
                (gr, "beam_graph_enabled", True),
                (deployment, "prefill_graph_enabled", True),
                (deployment, "mlu_streaming_head", True),
                (deployment, "mlu_split_long_prefix", True),
                (deployment, "candidate_width", (64, 128, 128)),
                (config.cache_config, "enable_prefix_caching", True),
                (config.scheduler_config, "enable_chunked_prefill", True),
                (config.parallel_config, "tensor_parallel_size", 2),
                (model, "dtype", torch.float16),
                (model, "enforce_eager", False),
                (hf, "hidden_size", 2048),
                (hf, "vocab_size", 151669),
                (_mlu_ops, "flash_attention", None),
            ):
                with self.subTest(field=field, value=value), patch.object(obj, field, value):
                    self.assertEqual(parent_kv_batch_sizes(gr, config, 16, sentinel.device), ())
            device.return_value = "MLU370-X8"
            self.assertEqual(parent_kv_batch_sizes(gr, config, 16, sentinel.device), ())

    def test_long_shared_tail_uses_only_live_rows_for_full_width(self) -> None:
        import torch

        from vllm_gr.v1.worker.mlu import native_decode

        prompt = torch.ones(1024, dtype=torch.int32)
        for count, depth, budget, beams_per_wave, expected_heads in (
            (128, 1, 8192, 64, [64] * 2),
            (128, 2, 8192, 64, [64] * 2),
            (128, 2, 1100, 32, [16] * 8),
            (128, 2, 1040, 16, [16] * 8),
            (13, 2, 8192, 16, [13]),
        ):
            with self.subTest(count=count, depth=depth, budget=budget):
                scorer = object.__new__(native_decode.MLUNativeBeamDecode)
                pool = Mock()
                pool.capture_reference.side_effect = lambda *_: nullcontext()
                pool.decode_suffix.side_effect = lambda *_, **__: nullcontext()
                scorer._long_tail = pool
                length = 1024 + depth
                scorer._cold_prefill = Mock(return_value=nullcontext(torch.arange(length)))
                model = Mock(side_effect=lambda *, input_ids, positions: input_ids[:, None])
                model.compute_logits.side_effect = lambda hidden: hidden.float()
                runner = SimpleNamespace(
                    model=model,
                    dtype=torch.float32,
                    device=torch.device("cpu"),
                    vocab_size=1,
                    vllm_config=SimpleNamespace(
                        scheduler_config=SimpleNamespace(max_num_batched_tokens=budget)
                    ),
                )
                prefixes = torch.full((count, depth), 7, dtype=torch.int32)
                with (
                    patch.object(native_decode, "set_forward_context", return_value=nullcontext()),
                    patch.object(
                        native_decode, "set_sp_forward_context", return_value=nullcontext()
                    ),
                ):
                    result = scorer._score_long_shared_tail(runner, prompt, prefixes, 128)
                self.assertEqual(model.call_args_list[0].kwargs["input_ids"].numel(), length)
                waves = model.call_args_list[1:]
                self.assertEqual(len(waves), (count + beams_per_wave - 1) // beams_per_wave)
                for call in waves:
                    positions = call.kwargs["positions"]
                    if beams_per_wave >= 32:
                        self.assertTrue(
                            torch.equal(positions, torch.arange(992, length).repeat(beams_per_wave))
                        )
                    else:
                        self.assertEqual(positions.numel(), length)
                        self.assertFalse(positions[min(count, 16) * (32 + depth) :].any())
                heads = [call.args[0].size(0) for call in model.compute_logits.call_args_list]
                self.assertEqual(heads, expected_heads)
                torch.testing.assert_close(result[:count], torch.full((count, 1), 7.0))
                self.assertFalse(result[count:].any())
                pool.reset.assert_called_once_with()

    def test_ordinary_execute_preserves_native_args_and_unready_frames_fail_closed(self) -> None:
        from vllm_gr.v1.beam.dispatch import GR_RETIRE_OUTPUT_ATTR, GR_STAGE_OUTPUT_ATTR
        from vllm_gr.v1.worker.mlu.model_runner import MLUGRModelRunner, MLUModelRunner

        runner = object.__new__(MLUGRModelRunner)
        with patch.object(MLUModelRunner, "execute_model", autospec=True) as execute:
            regular_frame = SimpleNamespace()
            self.assertIs(
                runner.execute_model(regular_frame, sentinel.intermediate_tensors, is_profile=True),
                execute.return_value,
            )
            execute.assert_called_once_with(
                runner, regular_frame, sentinel.intermediate_tensors, is_profile=True
            )
            execute.reset_mock()

            for attribute in (GR_STAGE_OUTPUT_ATTR, GR_RETIRE_OUTPUT_ATTR):
                frame = SimpleNamespace(**{attribute: sentinel.metadata})
                with self.assertRaisesRegex(
                    RuntimeError, "GR stage received before model initialization"
                ):
                    runner.execute_model(frame)
            execute.assert_not_called()

    def test_failed_native_model_load_fences_attention_cache(self) -> None:
        from vllm_gr.config.models import GRConfig
        from vllm_gr.v1.worker.mlu import model_runner

        runner = object.__new__(model_runner.MLUGRModelRunner)
        with (
            patch.object(
                GRConfig, "from_vllm_config", return_value=SimpleNamespace(beam_max_width=None)
            ),
            patch.object(
                model_runner.MLUModelRunner,
                "load_model",
                autospec=True,
                side_effect=RuntimeError("load"),
            ),
            patch.object(model_runner, "fence_attention_selection_cache") as fence,
        ):
            runner.vllm_config = sentinel.config
            with self.assertRaisesRegex(RuntimeError, "load"):
                runner.load_model()
            fence.assert_called_once_with()


if __name__ == "__main__":
    main()
