"""Offline tests for the provider cache capability registry."""

from __future__ import annotations

import dataclasses
import math
import unittest
from dataclasses import replace

from my_agent.cache_capabilities import (
    CacheCapability,
    cache_cost_estimate,
    capability_for,
    compaction_decision,
    responses_supported,
    should_warm_cache,
)

TOKENROUTER_TESTED_MODEL = "deepseek/deepseek-v4.1-flash-1017-free"


def new_openai(model="gpt-6.2-sol"):
    return capability_for("openai", model)


class CapabilityForTests(unittest.TestCase):
    def test_official_new_models_auto_use_responses_with_explicit_cache(self) -> None:
        cap = new_openai()
        self.assertEqual(cap.provider, "openai")
        self.assertEqual(cap.model, "gpt-6.2-sol")
        self.assertEqual(cap.transport, "responses")
        self.assertTrue(cap.supports_responses)
        self.assertTrue(cap.explicit_breakpoints)
        self.assertFalse(cap.implicit_breakpoints)
        self.assertTrue(cap.prompt_cache_key)
        self.assertTrue(cap.diagnostics)
        self.assertTrue(cap.previous_response_id)
        self.assertEqual(cap.retention_options, ())
        self.assertEqual(cap.ttl_options, ("30m", "12h"))
        self.assertEqual(cap.min_cacheable_tokens, 1024)
        self.assertEqual(cap.cache_read_multiplier, 0.05)
        self.assertEqual(cap.cache_write_30m_multiplier, 1.25)
        self.assertEqual(cap.cache_write_12h_multiplier, 2.5)
        self.assertTrue(cap.tool_choice_none)
        self.assertTrue(cap.streaming)

    def test_new_model_parse_covers_gpt_56_and_later_majors(self) -> None:
        for model in ("gpt-5.6", "gpt-5.6-mini", "gpt-6", "gpt-6.0", "gpt-7.1"):
            with self.subTest(model=model):
                cap = new_openai(model)
                self.assertTrue(cap.explicit_breakpoints, model)
                self.assertEqual(cap.min_cacheable_tokens, 1024, model)
                self.assertEqual(cap.ttl_options, ("30m", "12h"), model)

    def test_read_discount_models_and_default_new_read_multiplier(self) -> None:
        for model in ("gpt-6.3-astra", "gpt-6.2-astra", "gpt-6.2-sol",
                      "gpt-6.1-sol", "gpt-6.1-terra", "gpt-6.1-terra-2026"):
            with self.subTest(model=model):
                self.assertEqual(new_openai(model).cache_read_multiplier, 0.05)
        for model in ("gpt-5.6", "gpt-6.0", "gpt-6.4", "gpt-7.1"):
            with self.subTest(model=model):
                self.assertEqual(new_openai(model).cache_read_multiplier, 0.1)

    def test_official_base_url_variants_still_auto_select_responses(self) -> None:
        for base_url in ("", "https://api.openai.com/v1",
                         "https://api.openai.com/v1/"):
            with self.subTest(base_url=base_url):
                cap = capability_for("openai", "gpt-5.6", base_url=base_url)
                self.assertEqual(cap.transport, "responses")
                self.assertTrue(cap.explicit_breakpoints)

    def test_non_official_openai_routes_are_not_claimed_as_official(self) -> None:
        cases = (
            {"base_url": "https://proxy.example/v1"},
            {"base_url": "http://api.openai.com/v1"},
            {"base_url": "https://api.openai.com/v1", "custom_endpoint": True},
            {"custom_endpoint": True},
        )
        for kwargs in cases:
            with self.subTest(kwargs=kwargs):
                cap = capability_for("openai", "gpt-6.2-sol", **kwargs)
                self.assertEqual(cap.transport, "chat")
                self.assertFalse(cap.supports_responses)
                self.assertFalse(cap.explicit_breakpoints)
                self.assertTrue(cap.implicit_breakpoints)
                self.assertIsNone(cap.cache_read_multiplier)
                self.assertIsNone(cap.cache_write_30m_multiplier)
                self.assertFalse(cap.diagnostics)
                self.assertFalse(cap.prompt_cache_key)

    def test_forced_chat_for_new_official_model_drops_responses_only_claims(self) -> None:
        cap = capability_for("openai", "gpt-6.2-sol", requested_transport="chat")
        self.assertEqual(cap.transport, "chat")
        self.assertFalse(cap.supports_responses)
        self.assertFalse(cap.explicit_breakpoints)
        self.assertTrue(cap.implicit_breakpoints)
        self.assertFalse(cap.diagnostics)
        self.assertFalse(cap.previous_response_id)
        # Model-level pricing/profile claims remain.
        self.assertEqual(cap.cache_read_multiplier, 0.05)
        self.assertEqual(cap.min_cacheable_tokens, 1024)
        self.assertTrue(cap.tool_choice_none)

    def test_earlier_official_models_are_implicit_with_retention(self) -> None:
        auto = capability_for("openai", "gpt-4.1")
        self.assertEqual(auto.transport, "chat")
        self.assertFalse(auto.supports_responses)
        cap = capability_for(
            "openai", "gpt-4.1", requested_transport="responses")
        self.assertEqual(cap.transport, "responses")
        self.assertTrue(cap.supports_responses)
        self.assertFalse(cap.explicit_breakpoints)
        self.assertTrue(cap.implicit_breakpoints)
        self.assertEqual(cap.retention_options, ("in_memory", "24h"))
        self.assertEqual(cap.ttl_options, ())
        self.assertIsNone(cap.min_cacheable_tokens)
        self.assertTrue(cap.prompt_cache_key)
        self.assertFalse(cap.diagnostics)
        self.assertTrue(cap.previous_response_id)
        self.assertIsNone(cap.cache_read_multiplier)
        self.assertEqual(cap.cache_write_30m_multiplier, 1.0)
        self.assertIsNone(cap.cache_write_12h_multiplier)
        self.assertTrue(cap.tool_choice_none)
        self.assertTrue(cap.streaming)

    def test_gpt_54_and_55_have_24h_only_retention(self) -> None:
        for model in ("gpt-5.4", "gpt-5.5", "gpt-5.5-pro"):
            with self.subTest(model=model):
                cap = capability_for(
                    "openai", model, requested_transport="responses")
                self.assertEqual(cap.retention_options, ("24h",))
                self.assertFalse(cap.explicit_breakpoints)
        for model in ("gpt-5", "gpt-5.2", "o3"):
            with self.subTest(model=model):
                cap = capability_for(
                    "openai", model, requested_transport="responses")
                self.assertEqual(cap.retention_options, ("in_memory", "24h"))

    def test_anthropic_uses_messages_transport_with_explicit_breakpoints(self) -> None:
        cap = capability_for("anthropic", "claude-sonnet-4-5")
        self.assertEqual(cap.transport, "anthropic")
        self.assertFalse(cap.supports_responses)
        self.assertTrue(cap.explicit_breakpoints)
        self.assertFalse(cap.implicit_breakpoints)
        self.assertFalse(cap.prompt_cache_key)
        self.assertFalse(cap.diagnostics)
        self.assertFalse(cap.previous_response_id)
        self.assertEqual(cap.retention_options, ())
        self.assertEqual(cap.ttl_options, ())
        self.assertIsNone(cap.min_cacheable_tokens)
        self.assertIsNone(cap.cache_read_multiplier)
        self.assertIsNone(cap.cache_write_12h_multiplier)
        self.assertTrue(cap.tool_choice_none)
        self.assertTrue(cap.streaming)
        # A forced Responses request cannot move a native Anthropic route.
        forced = capability_for("anthropic", "claude-sonnet-4-5",
                                requested_transport="responses")
        self.assertEqual(forced.transport, "anthropic")
        self.assertFalse(forced.supports_responses)
        # Custom Anthropic endpoints do not claim tool_choice="none".
        custom = capability_for("anthropic", "claude-sonnet-4-5",
                                custom_endpoint=True)
        self.assertFalse(custom.tool_choice_none)

    def test_tokenrouter_deepseek_and_other_compatible_routes_use_chat(self) -> None:
        cases = (
            ("tokenrouter", TOKENROUTER_TESTED_MODEL),
            ("tokenrouter", "deepseek/deepseek-v4.1-flash-1017"),
            ("deepseek", "deepseek-chat"),
            ("openrouter", "some/model"),
            ("some-gateway", "some-model"),
        )
        for provider, model in cases:
            with self.subTest(provider=provider, model=model):
                cap = capability_for(provider, model)
                self.assertEqual(cap.transport, "chat")
                self.assertFalse(cap.supports_responses)
                self.assertFalse(cap.explicit_breakpoints)
                self.assertTrue(cap.implicit_breakpoints)
                self.assertIsNone(cap.min_cacheable_tokens)
                self.assertIsNone(cap.cache_read_multiplier)
                self.assertIsNone(cap.cache_write_30m_multiplier)
                self.assertIsNone(cap.cache_write_12h_multiplier)
                self.assertFalse(cap.prompt_cache_key)
                self.assertFalse(cap.diagnostics)
                self.assertFalse(cap.previous_response_id)
                self.assertFalse(cap.tool_choice_none)
                self.assertTrue(cap.streaming)

    def test_unknown_custom_chat_does_not_claim_streaming_or_tool_choice(self) -> None:
        cap = capability_for("my-gateway", "some-model",
                             base_url="https://gateway.example/v1",
                             custom_endpoint=True)
        self.assertEqual(cap.transport, "chat")
        self.assertTrue(cap.implicit_breakpoints)
        self.assertFalse(cap.streaming)
        self.assertFalse(cap.tool_choice_none)

    def test_forced_responses_custom_route_is_conservative(self) -> None:
        cap = capability_for("my-gateway", "some-model",
                             base_url="https://gateway.example/v1",
                             custom_endpoint=True,
                             requested_transport="responses")
        self.assertEqual(cap.transport, "responses")
        self.assertTrue(cap.supports_responses)
        self.assertFalse(cap.explicit_breakpoints)
        self.assertTrue(cap.implicit_breakpoints)
        self.assertFalse(cap.diagnostics)
        self.assertFalse(cap.prompt_cache_key)
        self.assertFalse(cap.previous_response_id)
        self.assertIsNone(cap.min_cacheable_tokens)
        self.assertIsNone(cap.cache_read_multiplier)
        self.assertIsNone(cap.cache_write_30m_multiplier)
        self.assertTrue(cap.tool_choice_none)
        self.assertTrue(cap.streaming)

    def test_forced_responses_tested_tokenrouter_claims_probed_gateway_cache(self) -> None:
        cap = capability_for(
            "tokenrouter", TOKENROUTER_TESTED_MODEL,
            base_url="https://api.tokenrouter.com/v1",
            requested_transport="responses")
        self.assertEqual(cap.transport, "responses")
        self.assertTrue(cap.supports_responses)
        self.assertTrue(cap.explicit_breakpoints)
        self.assertTrue(cap.implicit_breakpoints)
        self.assertTrue(cap.prompt_cache_key)
        self.assertFalse(cap.diagnostics)
        self.assertFalse(cap.previous_response_id)
        self.assertEqual(cap.ttl_options, ("30m",))
        self.assertEqual(cap.min_cacheable_tokens, 256)
        self.assertIsNone(cap.cache_read_multiplier)
        self.assertTrue(cap.tool_choice_none)
        self.assertTrue(cap.streaming)
        # Auto mode still keeps this gateway on Chat Completions.
        auto = capability_for(
            "tokenrouter", TOKENROUTER_TESTED_MODEL,
            base_url="https://api.tokenrouter.com/v1")
        self.assertEqual(auto.transport, "chat")
        self.assertFalse(auto.explicit_breakpoints)

    def test_forced_responses_official_model_on_custom_route_stays_unclaimed(self) -> None:
        cap = capability_for("openai", "gpt-6.2-sol",
                             base_url="https://proxy.example/v1",
                             custom_endpoint=True,
                             requested_transport="responses")
        self.assertEqual(cap.transport, "responses")
        self.assertFalse(cap.explicit_breakpoints)
        self.assertFalse(cap.diagnostics)
        self.assertFalse(cap.prompt_cache_key)
        self.assertIsNone(cap.cache_read_multiplier)
        self.assertIsNone(cap.cache_write_30m_multiplier)
        self.assertIsNone(cap.cache_write_12h_multiplier)

    def test_route_normalization(self) -> None:
        cap = capability_for(" OpenAI ", "GPT-6.2-SOL")
        self.assertEqual(cap.provider, "openai")
        self.assertEqual(cap.model, "GPT-6.2-SOL")
        self.assertEqual(cap.cache_read_multiplier, 0.05)
        prefixed = capability_for("openai", "openai/gpt-5.6")
        self.assertEqual(prefixed.model, "gpt-5.6")
        bare = capability_for("", "gpt-5.6")
        self.assertEqual(bare.provider, "openai")
        self.assertEqual(bare.transport, "responses")
        split = capability_for("", "tokenrouter/deepseek-chat")
        self.assertEqual(split.provider, "tokenrouter")
        self.assertEqual(split.model, "deepseek-chat")
        self.assertEqual(split.transport, "chat")


class ResponsesSupportedTests(unittest.TestCase):
    def test_auto_responses_only_for_official_openai(self) -> None:
        self.assertFalse(responses_supported("openai", "gpt-4.1"))
        self.assertTrue(responses_supported("openai", "gpt-5.6"))
        self.assertTrue(responses_supported(
            "openai", "gpt-5.6", base_url="https://api.openai.com/v1"))
        self.assertTrue(responses_supported(
            "openai", "gpt-4.1", requested_transport="responses"))
        self.assertFalse(responses_supported(
            "openai", "gpt-4.1", base_url="https://proxy.example/v1"))
        self.assertFalse(responses_supported(
            "openai", "gpt-4.1", custom_endpoint=True))
        self.assertFalse(responses_supported("tokenrouter", TOKENROUTER_TESTED_MODEL))
        self.assertFalse(responses_supported("deepseek", "deepseek-chat"))
        self.assertFalse(responses_supported("my-gateway", "some-model",
                                             custom_endpoint=True))
        self.assertFalse(responses_supported("anthropic", "claude-sonnet-4-5"))

    def test_forced_responses_is_allowed_for_compatible_routes_only(self) -> None:
        for provider, model in (("tokenrouter", TOKENROUTER_TESTED_MODEL),
                                ("deepseek", "deepseek-chat"),
                                ("my-gateway", "some-model")):
            with self.subTest(provider=provider):
                self.assertTrue(responses_supported(
                    provider, model, requested_transport="responses"))
        self.assertFalse(responses_supported(
            "anthropic", "claude-sonnet-4-5", requested_transport="responses"))
        self.assertFalse(responses_supported(
            "openai", "gpt-6.2-sol", requested_transport="chat"))


class CacheCapabilityDataclassTests(unittest.TestCase):
    def test_fields_are_exact_and_frozen(self) -> None:
        expected = [
            "provider", "model", "transport", "supports_responses",
            "explicit_breakpoints", "implicit_breakpoints",
            "prompt_cache_key", "diagnostics", "previous_response_id",
            "retention_options", "ttl_options", "min_cacheable_tokens",
            "cache_read_multiplier", "cache_write_30m_multiplier",
            "cache_write_12h_multiplier", "tool_choice_none", "streaming",
        ]
        self.assertEqual(
            [field.name for field in dataclasses.fields(CacheCapability)],
            expected)
        cap = new_openai()
        with self.assertRaises(dataclasses.FrozenInstanceError):
            cap.provider = "other"  # type: ignore[misc]

    def test_minimal_construction_defaults_to_unclaimed(self) -> None:
        cap = CacheCapability(provider="x", model="y", transport="chat",
                              supports_responses=False)
        self.assertFalse(cap.explicit_breakpoints)
        self.assertEqual(cap.retention_options, ())
        self.assertIsNone(cap.cache_read_multiplier)
        self.assertFalse(cap.streaming)


class CacheCostEstimateTests(unittest.TestCase):
    def test_new_official_cost_uses_weighted_token_classes(self) -> None:
        # ordinary = 10000 - 4000 - 1000 - 500 = 4500
        # weighted = 4500 + 4000*0.05 + 1000*1.25 + 500*2.5 = 7200
        cost = cache_cost_estimate(
            new_openai(), input_tokens=10_000, cached_tokens=4_000,
            cache_write_30m_tokens=1_000, cache_write_12h_tokens=500,
            input_price_per_million=5.0)
        self.assertAlmostEqual(cost, 0.036)

    def test_earlier_official_cost_needs_no_read_multiplier_when_no_hits(self) -> None:
        cap = capability_for("openai", "gpt-4.1")
        cost = cache_cost_estimate(
            cap, input_tokens=10_000, cached_tokens=0,
            cache_write_30m_tokens=1_000, input_price_per_million=2.0)
        # Weighted 9000 ordinary + 1000 written at 1.0x = 10000 tokens.
        self.assertAlmostEqual(cost, 0.02)

    def test_missing_multiplier_for_used_class_returns_none(self) -> None:
        earlier = capability_for("openai", "gpt-4.1")
        self.assertIsNone(cache_cost_estimate(
            earlier, input_tokens=10_000, cached_tokens=100,
            input_price_per_million=2.0))
        self.assertIsNone(cache_cost_estimate(
            earlier, input_tokens=10_000, cached_tokens=0,
            cache_write_12h_tokens=100, input_price_per_million=2.0))
        tokenrouter = capability_for("tokenrouter", TOKENROUTER_TESTED_MODEL)
        self.assertIsNone(cache_cost_estimate(
            tokenrouter, input_tokens=10_000, cached_tokens=100,
            input_price_per_million=1.0))

    def test_no_cached_or_write_tokens_needs_no_multipliers(self) -> None:
        tokenrouter = capability_for("tokenrouter", TOKENROUTER_TESTED_MODEL)
        cost = cache_cost_estimate(
            tokenrouter, input_tokens=1_000, cached_tokens=0,
            input_price_per_million=1.0)
        self.assertAlmostEqual(cost, 0.001)

    def test_unknown_or_invalid_inputs_return_none(self) -> None:
        cap = new_openai()
        cases = (
            dict(input_tokens=-1, cached_tokens=0, input_price_per_million=1.0),
            dict(input_tokens=100, cached_tokens=-1, input_price_per_million=1.0),
            dict(input_tokens=100, cached_tokens=60, cache_write_30m_tokens=50,
                 input_price_per_million=1.0),  # ordinary would be negative
            dict(input_tokens=100, cached_tokens=0, input_price_per_million=None),
            dict(input_tokens=100, cached_tokens=0, input_price_per_million=-1.0),
            dict(input_tokens=100, cached_tokens=0,
                 input_price_per_million=math.nan),
            dict(input_tokens=100, cached_tokens=0,
                 input_price_per_million=math.inf),
        )
        for kwargs in cases:
            with self.subTest(kwargs=kwargs):
                self.assertIsNone(cache_cost_estimate(cap, **kwargs))

    def test_known_free_price_estimates_to_zero(self) -> None:
        tokenrouter = capability_for("tokenrouter", TOKENROUTER_TESTED_MODEL)
        cost = cache_cost_estimate(
            tokenrouter, input_tokens=10_000, cached_tokens=9_000,
            input_price_per_million=0.0)
        self.assertEqual(cost, 0.0)


class ShouldWarmCacheTests(unittest.TestCase):
    def warm(self, capability=None, **overrides):
        kwargs = dict(prefix_tokens=100_000, predicted_reuses=2,
                      hit_probability=1.0, input_price_per_million=5.0)
        kwargs.update(overrides)
        return should_warm_cache(capability or new_openai(), **kwargs)

    def test_positive_expected_saving_warms(self) -> None:
        # Per hit: $0.50 avoided - $0.025 read = $0.475; two hits $0.95
        # against a $0.625 (1.25x) write -> $0.325 expected net.
        result = self.warm()
        self.assertEqual(set(result),
                         {"warm", "expected_net_saving_usd", "reason"})
        self.assertTrue(result["warm"])
        self.assertAlmostEqual(result["expected_net_saving_usd"], 0.325)
        self.assertIn("exceeds", result["reason"])

    def test_latency_value_can_tip_the_decision(self) -> None:
        # At 50% hit probability the token saving alone loses $0.15; a $0.20
        # per-hit latency value makes the expected net +$0.05.
        losing = self.warm(hit_probability=0.5)
        self.assertFalse(losing["warm"])
        self.assertAlmostEqual(losing["expected_net_saving_usd"], -0.15)
        winning = self.warm(hit_probability=0.5, latency_value_usd=0.20)
        self.assertTrue(winning["warm"])
        self.assertAlmostEqual(winning["expected_net_saving_usd"], 0.05)

    def test_fewer_than_two_reuses_never_warms_even_when_profitable(self) -> None:
        result = self.warm(predicted_reuses=1, latency_value_usd=1.0)
        self.assertFalse(result["warm"])
        self.assertGreater(result["expected_net_saving_usd"], 0)
        self.assertIn("fewer than 2 predicted reuses", result["reason"])

    def test_prefix_below_claimed_minimum_never_warms(self) -> None:
        result = self.warm(prefix_tokens=512, predicted_reuses=10)
        self.assertFalse(result["warm"])
        self.assertGreater(result["expected_net_saving_usd"], 0)
        self.assertIn("below minimum", result["reason"])

    def test_explicit_breakpoints_are_required(self) -> None:
        cap = replace(new_openai(), explicit_breakpoints=False,
                      implicit_breakpoints=True)
        result = self.warm(capability=cap)
        self.assertFalse(result["warm"])
        self.assertAlmostEqual(result["expected_net_saving_usd"], 0.325)
        self.assertIn("explicit cache breakpoints", result["reason"])

    def test_unknown_pricing_or_multipliers_return_no_saving(self) -> None:
        unknown_price = self.warm(input_price_per_million=None)
        self.assertFalse(unknown_price["warm"])
        self.assertIsNone(unknown_price["expected_net_saving_usd"])
        self.assertIn("price unknown", unknown_price["reason"])

        earlier = capability_for("openai", "gpt-4.1")  # read multiplier None
        unknown_read = self.warm(capability=earlier)
        self.assertFalse(unknown_read["warm"])
        self.assertIsNone(unknown_read["expected_net_saving_usd"])
        self.assertIn("read multiplier unknown", unknown_read["reason"])

        no_write = replace(new_openai(), cache_write_30m_multiplier=None,
                           cache_write_12h_multiplier=None)
        unknown_write = self.warm(capability=no_write)
        self.assertFalse(unknown_write["warm"])
        self.assertIsNone(unknown_write["expected_net_saving_usd"])
        self.assertIn("write multiplier unknown", unknown_write["reason"])

    def test_idle_gap_selects_write_tier_and_expiry(self) -> None:
        # 30m idle: still the 30m write tier.
        self.assertTrue(self.warm(idle_seconds=1800)["warm"])
        # 2h idle: the 12h write tier ($1.25) exceeds two hits ($0.95).
        two_hours = self.warm(idle_seconds=7200)
        self.assertFalse(two_hours["warm"])
        self.assertAlmostEqual(two_hours["expected_net_saving_usd"], -0.30)
        self.assertIn("does not exceed", two_hours["reason"])
        # 13h idle: beyond every claimed TTL, so the prefix would expire.
        expired = self.warm(idle_seconds=13 * 3600)
        self.assertFalse(expired["warm"])
        self.assertAlmostEqual(expired["expected_net_saving_usd"], -1.25)
        self.assertIn("exceeds claimed cache TTL", expired["reason"])

    def test_invalid_inputs_return_no_saving(self) -> None:
        for overrides in (dict(hit_probability=1.5), dict(hit_probability=-0.1),
                          dict(prefix_tokens=-1), dict(predicted_reuses=-1),
                          dict(idle_seconds=-1), dict(latency_value_usd=-1),
                          dict(prefix_tokens=0)):
            with self.subTest(overrides=overrides):
                result = self.warm(**overrides)
                self.assertFalse(result["warm"])
                self.assertIsNone(result["expected_net_saving_usd"])

    def test_free_route_latency_saving_needs_no_multipliers(self) -> None:
        tokenrouter = capability_for("tokenrouter", TOKENROUTER_TESTED_MODEL)
        result = self.warm(capability=tokenrouter, input_price_per_million=0.0,
                           latency_value_usd=0.10)
        self.assertFalse(result["warm"])  # implicit-only route cannot warm
        self.assertAlmostEqual(result["expected_net_saving_usd"], 0.20)


class CompactionDecisionTests(unittest.TestCase):
    def decide(self, capability=None, **overrides):
        kwargs = dict(
            estimated_tokens=100_000, budget_tokens=200_000,
            window_tokens=1_000_000, input_price_per_million=5.0,
            expected_future_calls=10, summary_tokens=20_000)
        kwargs.update(overrides)
        return compaction_decision(capability or new_openai(), **kwargs)

    def test_positive_saving_compacts_with_zero_hit_rate(self) -> None:
        # Removed 80k tokens save $0.40/call uncached; x10 calls = $4.00,
        # minus a $0.125 summary-prefix rewrite (20k * 1.25 * $5/1e6).
        result = self.decide(last_cached_tokens=0, last_input_tokens=100_000)
        self.assertEqual(set(result), {"action", "reason",
                                       "estimated_net_saving_usd",
                                       "cache_hit_rate"})
        self.assertEqual(result["action"], "compact")
        self.assertAlmostEqual(result["estimated_net_saving_usd"], 3.875)
        self.assertEqual(result["cache_hit_rate"], 0.0)

    def test_unknown_hit_rate_uses_conservative_lower_bound(self) -> None:
        # No observation: factor is min(1, read)=0.05, so $0.02/call x10
        # minus the $0.125 rewrite leaves +$0.075.
        result = self.decide()
        self.assertEqual(result["action"], "compact")
        self.assertAlmostEqual(result["estimated_net_saving_usd"], 0.075)
        self.assertIsNone(result["cache_hit_rate"])

    def test_high_hit_rate_with_nonpositive_saving_defers(self) -> None:
        # 95% hits: factor 0.05 + 0.95*0.05 = 0.0975; two future calls save
        # $0.078 against the $0.125 rewrite -> net -$0.047.
        result = self.decide(last_cached_tokens=95_000,
                             last_input_tokens=100_000,
                             expected_future_calls=2)
        self.assertEqual(result["action"], "defer")
        self.assertAlmostEqual(result["cache_hit_rate"], 0.95)
        self.assertAlmostEqual(result["estimated_net_saving_usd"], -0.047)
        self.assertIn("high cache hit", result["reason"])

    def test_high_hit_rate_with_positive_saving_still_compacts(self) -> None:
        result = self.decide(last_cached_tokens=95_000,
                             last_input_tokens=100_000)
        self.assertEqual(result["action"], "compact")
        self.assertAlmostEqual(result["estimated_net_saving_usd"], 0.265)

    def test_no_future_calls_defers(self) -> None:
        result = self.decide(expected_future_calls=0)
        self.assertEqual(result["action"], "defer")
        self.assertIn("no expected future calls", result["reason"])
        self.assertAlmostEqual(result["estimated_net_saving_usd"], -0.125)

    def test_high_info_loss_defers_unless_emergency(self) -> None:
        result = self.decide(last_cached_tokens=0, last_input_tokens=100_000,
                             info_loss=0.8)
        self.assertEqual(result["action"], "defer")
        self.assertIn("info loss", result["reason"])
        self.assertAlmostEqual(result["estimated_net_saving_usd"], 3.875)

        emergency = self.decide(
            estimated_tokens=900_000, budget_tokens=950_000,
            last_cached_tokens=0, last_input_tokens=900_000, info_loss=0.95,
            summary_tokens=100_000)
        self.assertEqual(emergency["action"], "compact")
        self.assertIn("emergency", emergency["reason"])

    def test_emergency_threshold_is_inclusive(self) -> None:
        result = self.decide(estimated_tokens=850_000, budget_tokens=900_000,
                             expected_future_calls=0, summary_tokens=100_000)
        self.assertEqual(result["action"], "compact")
        self.assertIn("emergency", result["reason"])

    def test_over_budget_compacts_even_with_unknown_pricing(self) -> None:
        result = self.decide(estimated_tokens=250_000,
                             input_price_per_million=None)
        self.assertEqual(result["action"], "compact")
        self.assertIn("over budget", result["reason"])
        self.assertIsNone(result["estimated_net_saving_usd"])

    def test_unknown_pricing_defers_when_not_over_budget(self) -> None:
        result = self.decide(input_price_per_million=None,
                             last_cached_tokens=50_000,
                             last_input_tokens=100_000)
        self.assertEqual(result["action"], "defer")
        self.assertIn("pricing unknown", result["reason"])
        self.assertIsNone(result["estimated_net_saving_usd"])
        self.assertEqual(result["cache_hit_rate"], 0.5)

    def test_missing_multipliers_count_as_unknown_pricing(self) -> None:
        earlier = capability_for("openai", "gpt-4.1")  # read None
        unknown_read = self.decide(
            capability=earlier, last_cached_tokens=50_000,
            last_input_tokens=100_000)
        self.assertEqual(unknown_read["action"], "defer")
        self.assertIsNone(unknown_read["estimated_net_saving_usd"])
        self.assertIn("pricing unknown", unknown_read["reason"])

        anthropic = capability_for("anthropic", "claude-sonnet-4-5")
        unknown_write = self.decide(
            capability=anthropic, last_cached_tokens=0,
            last_input_tokens=100_000)
        self.assertEqual(unknown_write["action"], "defer")
        self.assertIsNone(unknown_write["estimated_net_saving_usd"])

    def test_at_budget_is_not_over_budget(self) -> None:
        result = self.decide(estimated_tokens=200_000, budget_tokens=200_000,
                             expected_future_calls=0)
        self.assertEqual(result["action"], "defer")
        self.assertIn("no expected future calls", result["reason"])

    def test_summary_not_smaller_than_context_defers(self) -> None:
        result = self.decide(summary_tokens=100_000, last_cached_tokens=0,
                             last_input_tokens=100_000)
        self.assertEqual(result["action"], "defer")
        self.assertAlmostEqual(result["estimated_net_saving_usd"], -0.625)
        self.assertIn("not positive", result["reason"])

    def test_cache_hit_rate_is_none_when_unobserved_or_inconsistent(self) -> None:
        for cached, total in ((None, None), (10, None), (0, 0),
                              (100_001, 100_000), (-1, 100)):
            with self.subTest(cached=cached, total=total):
                result = self.decide(last_cached_tokens=cached,
                                     last_input_tokens=total)
                self.assertIsNone(result["cache_hit_rate"])

    def test_free_route_net_zero_defers_without_pricing_error(self) -> None:
        tokenrouter = capability_for("tokenrouter", TOKENROUTER_TESTED_MODEL)
        result = self.decide(capability=tokenrouter,
                             input_price_per_million=0.0)
        self.assertEqual(result["action"], "defer")
        self.assertEqual(result["estimated_net_saving_usd"], 0.0)
        self.assertIn("not positive", result["reason"])

    def test_invalid_inputs_defer(self) -> None:
        result = self.decide(estimated_tokens=-1)
        self.assertEqual(result["action"], "defer")
        self.assertIsNone(result["estimated_net_saving_usd"])
        self.assertIn("invalid", result["reason"])


if __name__ == "__main__":
    unittest.main()
