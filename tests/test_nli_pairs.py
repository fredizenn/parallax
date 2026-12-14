"""C: NLI pair construction on a real registry result table (NCT01175902, BP Period 1)."""
import random

from training.make_nli_pairs import pairs_from_table, parse_table

REG = ("Blood Pressure (BP), Period 1 | Type: PRIMARY | Time frame: 4 weeks | Measure: MEAN | "
       "Dispersion: Standard Deviation | Unit: mmHg | Description: systolic and diastolic BP at 4 weeks "
       "after use of eyedrops | systolic BP at 8am: Latanoprost, Period 1 (n=22): 121.82 (16.25); "
       "Dorzolamide/Timolol, Period 1 (n=22): 122.82 (17.90) | systolic BP at 10am: Latanoprost, "
       "Period 1 (n=22): 120.68 (12.76); Dorzolamide/Timolol, Period 1 (n=22): 119.14 (18.01)")


def test_parse_table_skips_metadata_and_n():
    title, rows = parse_table(REG)
    assert title == "Blood Pressure (BP), Period 1"
    assert [r for r, _ in rows] == ["systolic BP at 8am", "systolic BP at 10am"]
    group, value_text, value = rows[0][1][0]
    assert group == "Latanoprost, Period 1" and value_text == "121.82 (16.25)" and value.raw == "121.82"


def test_three_labels_per_cell_with_the_right_content():
    pairs = pairs_from_table("NCT01175902", REG, random.Random(0))
    first = [p for p in pairs if p["premise"].endswith("121.82 (16.25)")]
    by = {p["label"]: p["hypothesis"] for p in first}
    assert by["entailment"] == ("In NCT01175902, the systolic BP at 8am (Blood Pressure (BP), Period 1) "
                                "for Latanoprost, Period 1 was 121.82.")
    assert "122.82" in by["contradiction"] and "systolic BP at 8am" in by["contradiction"]
    assert "121.82" in by["neutral"] and "systolic BP at 10am" in by["neutral"]   # same value, other timepoint
    assert len(pairs) == 12                                                        # 4 cells x 3 labels


def test_neutral_from_another_table_when_only_one_row():
    one_row = "Blood Pressure (BP), Period 2 | diastolic BP at 8am: Latanoprost, Period 2 (n=22): 76.45 (7.71)"
    pairs = pairs_from_table("NCT01175902", one_row, random.Random(0), ["Blood Pressure (BP), Period 1"])
    neutral = [p for p in pairs if p["label"] == "neutral"]
    assert len(neutral) == 1 and "(Blood Pressure (BP), Period 1)" in neutral[0]["hypothesis"]