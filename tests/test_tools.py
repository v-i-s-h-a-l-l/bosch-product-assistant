"""Scenario-level tests for the deterministic tool layer (no LLM involved)."""


# ---- S1 exact lookup ----------------------------------------------------------------------

def test_discontinued_lookup_bundles_replacement(run_tool):
    out = run_tool("lookup_product", identifier="GBA18V20")
    assert out["product"]["status"] == "Discontinued"
    assert out["official_replacement"]["model_number"] == "GBA18V80C"
    assert any("MSRP higher" in d for d in out["official_replacement"]["differences_vs_original"])


def test_upc_with_leading_zeros(run_tool):
    out = run_tool("lookup_product", identifier="000346265422")
    assert out["product"]["model_number"] == "GBA18V20"


def test_shared_upc_is_flagged(run_tool):
    out = run_tool("lookup_product", identifier="000346655124")
    assert out["match_type"] == "upc_shared"
    assert {p["model_number"] for p in out["products"]} == {"GSR12V-600N", "ITDT403121"}


def test_base_model_returns_all_variants_including_profactor(run_tool):
    out = run_tool("lookup_product", identifier="GBH18V-100")
    assert out["match_type"] == "family"
    variants = [v for fam in out["families"] for v in fam["variants"]]
    assert len(variants) == 10
    prices = {v["model_number"]: v["msrp_usd"] for v in variants}
    assert prices["GBH18V-100N"] == 199.0 and prices["GBH18V-100B"] == 329.0


def test_unknown_model(run_tool):
    assert run_tool("lookup_product", identifier="XYZ-9999")["match_type"] == "none"


def test_typo_in_model_number_suggests_closest(run_tool):
    out = run_tool("lookup_product", identifier="GSR18V-535CM")
    assert out["match_type"] == "no_exact_match"
    assert out["did_you_mean"][0]["model_number"] == "GSR18V-535CN"


def test_brand_plus_number_collision_is_disambiguated(run_tool):
    out = run_tool("lookup_product", identifier="Dremel 8240")
    names = {fam["family"] for fam in out["families"]}
    assert names == {"8240", "8240-KIT"}


# ---- S3 filtering -------------------------------------------------------------------------

def test_brushless_18v_impact_drivers_under_200(run_tool):
    out = run_tool("find_products", filters={"product_type": "Impact Driver", "battery_platform": "18V",
                                             "motor_type": "Brushless", "max_price": 200}, limit=10)
    assert out["total_products"] > 0
    for item in out["results"]:
        assert item["msrp_usd"] <= 200 and item["motor"] == "Brushless" and "18V" in item["platform"]


def test_torque_filter_groups_families(run_tool):
    out = run_tool("find_products", filters={"product_type": "Impact Driver", "spec_filters": [
        {"key": "max_torque_in_lbs", "op": "gt", "value": 1800}]}, limit=10)
    assert out["total_families"] == 4


def test_large_result_set_returns_facets(run_tool):
    out = run_tool("find_products", filters={"tier": "PROFACTOR"})
    assert "facets" in out and out["total_families"] > out["showing"]


def test_mm_input_is_converted(run_tool):
    out = run_tool("find_products", query="drill bit", filters={"spec_filters": [
        {"key": "diameter_in", "op": "eq", "value": 6, "unit": "mm"}]})
    assert any("6 mm" in note for note in out["notes"])


def test_typos_in_query_are_corrected(run_tool):
    out = run_tool("find_products", query="dremmel rotery tool")
    assert any("dremmel" in note for note in out["notes"])
    assert out["results"][0]["brand"] == "Dremel"


def test_unknown_spec_key_returns_suggestions(run_tool):
    out = run_tool("find_products", filters={"spec_filters": [{"key": "torque", "op": "gt", "value": 1}]})
    assert "error" in out and "max_torque_in_lbs" in out["did_you_mean"]


def test_invalid_arguments_do_not_raise(run_tool):
    out = run_tool("compare_products", models=["GDR18V-250N"])
    assert out["error"] == "Invalid arguments."


# ---- S4 / S7 variants & comparison --------------------------------------------------------

def test_kit_price_delta_is_computed(run_tool):
    out = run_tool("get_variants", model="GSB18V-190")
    rows = {v["model_number"]: v for v in out["families"][0]["variants"]}
    assert rows["GSB18V-190B"]["vs_tool_only_usd"] == 120.0


def test_compare_marks_missing_values(run_tool):
    out = run_tool("compare_products", models=["GDR18V-250N", "GDR18V-75CN"])
    assert out["computed"]["cheapest"] == "GDR18V-75CN"
    assert out["computed"]["msrp_difference_usd"] == 16.01


# ---- S5 compatibility ---------------------------------------------------------------------

def test_battery_fits_same_platform(run_tool):
    out = run_tool("check_compatibility", item="GBA18V80C", target="GSR18V-535CN")
    assert out["verdict"] == "compatible_per_catalog"


def test_bosch_12v_battery_fits_dremel_8240(run_tool):
    out = run_tool("check_compatibility", item="Bosch 12V battery", target="8240-N/10")
    assert out["verdict"] == "compatible_per_catalog"


def test_competitor_battery_is_not_stated(run_tool):
    out = run_tool("check_compatibility", item="Milwaukee batteries", target="GSR18V-535CN")
    assert out["verdict"] == "not_stated_in_catalog"


def test_t_shank_blade_fits_dewalt_jigsaw(run_tool):
    out = run_tool("check_compatibility", item="T267C0", target="DeWalt jigsaw")
    assert out["verdict"] == "compatible_per_catalog"


def test_accessory_lists_dremel_4000(run_tool):
    out = run_tool("find_products", filters={"compatible_with": "Dremel 4000"})
    assert out["total_products"] >= 100


# ---- S6 lifecycle -------------------------------------------------------------------------

def test_no_replacement_prefers_same_family(run_tool):
    out = run_tool("get_alternatives", model="GSR18V-30B15")
    assert "replacement_note" in out
    assert {v["model_number"] for v in out["same_family_active_variants"]} >= {"GSR18V-30B"}


def test_cross_platform_replacement_is_flagged(run_tool):
    out = run_tool("get_alternatives", model="GSB12V-535B2")
    diffs = " ".join(out["official_replacement"]["differences_vs_original"])
    assert "Different battery platform" in diffs


def test_stale_coming_soon_is_flagged(run_tool):
    out = run_tool("lookup_product", identifier="GDR18V-55CPN")
    assert "already passed" in out["product"]["status_note"]
    siblings = {v["model_number"]: v["status"] for v in out["same_family_variants"]}
    assert siblings["GDR18V-55CPB15"] == "Active"


def test_discontinued_retailers_are_not_presented_as_buyable(run_tool):
    out = run_tool("lookup_product", identifier="GBA18V20")
    assert "do not suggest it can be bought" in out["product"]["retailer_note"]


# ---- S9 missing data ----------------------------------------------------------------------

def test_detail_keeps_every_askable_field(run_tool):
    """Guard against token-saving cuts turning answerable questions into 'not listed'."""
    product = run_tool("lookup_product", identifier="GBA18V20")["product"]
    assert product["certifications"] == "UL, CSA" and product["country_of_origin"] == "Hungary"
    assert "since 2008" in product["long_description"]  # full description, not truncated


def test_missing_fields_are_explicit(run_tool):
    out = run_tool("lookup_product", identifier="56-DGT2")
    assert "technical specs" in out["product"]["not_listed_in_catalog"]


# ---- regressions found by the model comparison -----------------------------------------------

def test_search_cards_show_the_filtered_spec(run_tool):
    out = run_tool("find_products", filters={"product_type": "Impact Driver", "spec_filters": [
        {"key": "max_torque_in_lbs", "op": "gt", "value": 1800}]})
    assert all(item["specs"]["max_torque_in_lbs"] > 1800 for item in out["results"])


def test_variant_table_lists_retailers(run_tool):
    out = run_tool("lookup_product", identifier="Dremel 8240")
    assert all(v["listed_retailers"] for fam in out["families"] for v in fam["variants"])


def test_battery_question_about_dremel_8240_means_the_tool(run_tool):
    out = run_tool("check_compatibility", item="Bosch 12V battery", target="Dremel 8240")
    assert out["verdict"] == "compatible_per_catalog"
    assert out["target"]["model_number"].startswith("8240-")


def test_battery_without_compatibility_list_still_says_what_it_fits(run_tool):
    out = run_tool("check_compatibility", item="GBA18V80C", target="Milwaukee tools")
    assert out["verdict"] == "not_stated_in_catalog"
    fit = out["item_fits_per_catalog"]
    assert "18V" in fit["battery_platform"] and "every Bosch 18V tool" in fit["catalog_description"]


def test_line_laser_filter_covers_every_line_laser_type(run_tool):
    """Regression: the single product typed "Line Laser" hid all other line lasers."""
    for wanted in ("Line Laser", "line lasers"):
        out = run_tool("find_products", filters={"product_type": wanted, "bluetooth": True, "spec_filters": [
            {"key": "beam_color", "op": "contains", "value": "green"}]})
        assert out["total_products"] > 20


def test_cap_json_fallback_respects_limit():
    """Regression: re-escaping quotes in the fallback used to push the result past max_chars."""
    import json
    from app.tools.registry import cap_json
    text = cap_json({"x": '"' * 5000}, 1000)
    assert len(text) <= 1000
    json.loads(text)
