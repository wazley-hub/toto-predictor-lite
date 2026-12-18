import base64
from collections import Counter
from itertools import combinations
from datetime import datetime
from io import BytesIO
from pathlib import Path

import pandas as pd
import requests
import streamlit as st
import streamlit.components.v1 as components


def render_backtest_table(frame):
    """Paparkan kandungan jadual sebagai baris biasa dalam expander."""
    if frame is None or frame.empty:
        st.caption("Tiada data untuk dipaparkan.")
        return

    columns = list(frame.columns)
    column_count = max(1, len(columns))
    grid_style = (
        f"display:grid;grid-template-columns:repeat({column_count},minmax(0,1fr));"
        "gap:0;width:100%;"
    )
    header_cells = "".join(
        '<div style="padding:8px 6px;font-weight:700;color:#263445;'
        'border-bottom:1px solid #d8e0e8;min-width:0;overflow-wrap:anywhere;">'
        f"{str(column)}</div>"
        for column in columns
    )
    rows = []
    for values in frame.itertuples(index=False, name=None):
        cells = "".join(
            '<div style="padding:8px 6px;color:#344054;min-width:0;'
            'overflow-wrap:anywhere;border-bottom:1px solid #edf0f3;">'
            f"{str(value) if pd.notna(value) else ''}</div>"
            for value in values
        )
        rows.append(f'<div style="{grid_style}">{cells}</div>')

    html = (
        '<div style="width:100%;margin:0;padding:0;background:transparent;">'
        f'<div style="{grid_style}">{header_cells}</div>'
        + "".join(rows)
        + "</div>"
    )
    st.markdown(html, unsafe_allow_html=True)

from ranking_engine import (
    family_recency,
    rank_candidates_consensus,
    rank_three_digit,
    recent_family_keys,
    route_chance,
    route_lift,
    three_digit_net,
)


def _pad4(value):
    text = str(value).strip()
    if text.endswith(".0"):
        text = text[:-2]
    return "".join(char for char in text if char.isdigit()).zfill(4)[-4:]


def _key4(value):
    return "".join(sorted(_pad4(value)))


def _pair_key(value):
    return "".join(sorted(str(value).zfill(2)[-2:]))


@st.cache_data(show_spinner=False)
def build_2d_missing_first_digit_engine(
    history, first, second, third, bridge_v1_df, bridge_v2_df, lookback=100
):
    """2D hadiah kedua + missing + satu digit hadiah pertama."""
    second_positions = list(combinations(range(4), 2))
    first_positions = range(4)
    frame = history.reset_index(drop=True) if history is not None else pd.DataFrame()
    start = max(0, len(frame) - int(lookback) - 1)
    stop = max(0, len(frame) - 1)
    route_hits = Counter()
    second_draw_hits = Counter()
    first_draw_hits = Counter()
    transitions = 0

    for index in range(start, stop):
        source_first = _pad4(frame.iloc[index]["first"])
        source_second = _pad4(frame.iloc[index]["second"])
        source_top3 = [
            _pad4(frame.iloc[index][column])
            for column in ("first", "second", "third")
        ]
        missing_digits = sorted(set("0123456789") - set("".join(source_top3)))
        targets = {
            _key4(frame.iloc[index + 1][column])
            for column in ("first", "second", "third")
        }
        second_hit_now = set()
        first_hit_now = set()
        for left, right in second_positions:
            second_label = f"{left + 1}+{right + 1}"
            duo = source_second[left] + source_second[right]
            for first_index in first_positions:
                hit = any(
                    _key4(f"{duo}{missing}{source_first[first_index]}") in targets
                    for missing in missing_digits
                )
                if hit:
                    route_hits[(second_label, first_index + 1)] += 1
                    second_hit_now.add(second_label)
                    first_hit_now.add(first_index + 1)
        for label in second_hit_now:
            second_draw_hits[label] += 1
        for position in first_hit_now:
            first_draw_hits[position] += 1
        transitions += 1

    second_audit = pd.DataFrame([
        {
            "Kedudukan 2D": f"{left + 1}+{right + 1}",
            "Hit Draw": second_draw_hits[f"{left + 1}+{right + 1}"],
            "Draw Diuji": transitions,
            "Hit Rate %": round(
                second_draw_hits[f"{left + 1}+{right + 1}"] / transitions * 100, 1
            ) if transitions else 0,
        }
        for left, right in second_positions
    ]).sort_values(["Hit Draw", "Kedudukan 2D"], ascending=[False, True]).reset_index(drop=True)

    first_audit = pd.DataFrame([
        {
            "Kedudukan Digit 1st": position,
            "Hit Draw": first_draw_hits[position],
            "Draw Diuji": transitions,
            "Hit Rate %": round(first_draw_hits[position] / transitions * 100, 1)
            if transitions else 0,
        }
        for position in range(1, 5)
    ]).sort_values(
        ["Hit Draw", "Kedudukan Digit 1st"], ascending=[False, True]
    ).reset_index(drop=True)

    joint_audit = pd.DataFrame([
        {
            "Kedudukan 2D": f"{left + 1}+{right + 1}",
            "Kedudukan Digit 1st": first_position,
            "Hit Draw": route_hits[(f"{left + 1}+{right + 1}", first_position)],
            "Draw Diuji": transitions,
            "Hit Rate %": round(
                route_hits[(f"{left + 1}+{right + 1}", first_position)]
                / transitions * 100, 1
            ) if transitions else 0,
        }
        for left, right in second_positions
        for first_position in range(1, 5)
    ]).sort_values(
        ["Hit Draw", "Kedudukan 2D", "Kedudukan Digit 1st"],
        ascending=[False, True, True],
    ).reset_index(drop=True)

    best_second_hits = int(second_audit["Hit Draw"].max()) if not second_audit.empty else 0
    best_first_hits = int(first_audit["Hit Draw"].max()) if not first_audit.empty else 0
    selected_second = second_audit.loc[
        second_audit["Hit Draw"].eq(best_second_hits), "Kedudukan 2D"
    ].astype(str).tolist()
    selected_first = first_audit.loc[
        first_audit["Hit Draw"].eq(best_first_hits), "Kedudukan Digit 1st"
    ].astype(int).tolist()

    current_first = _pad4(first)
    current_second = _pad4(second)
    current_top3 = [_pad4(first), _pad4(second), _pad4(third)]
    current_missing = sorted(set("0123456789") - set("".join(current_top3)))
    bridge_v1 = {
        _key4(number): _pad4(number)
        for number in bridge_v1_df.get("No", pd.Series(dtype=str)).astype(str)
    } if bridge_v1_df is not None and not bridge_v1_df.empty else {}
    bridge_v2 = {
        _key4(number): _pad4(number)
        for number in bridge_v2_df.get("No", pd.Series(dtype=str)).astype(str)
    } if bridge_v2_df is not None and not bridge_v2_df.empty else {}

    pair_groups = []
    pair_group_lookup = {}
    for left, right in second_positions:
        second_label = f"{left + 1}+{right + 1}"
        duo = current_second[left] + current_second[right]
        duo_key = _pair_key(duo)
        if duo_key not in pair_group_lookup:
            pair_group_lookup[duo_key] = {
                "2D": duo, "Kedudukan": [],
            }
            pair_groups.append(pair_group_lookup[duo_key])
        pair_group_lookup[duo_key]["Kedudukan"].append(second_label)

    all_rows = []
    for pair_group in pair_groups:
        duo = pair_group["2D"]
        second_label = " / ".join(dict.fromkeys(pair_group["Kedudukan"]))
        for first_index in first_positions:
            first_digit = current_first[first_index]
            for missing in current_missing:
                generated = f"{duo}{missing}{first_digit}"
                key = _key4(generated)
                all_rows.append({
                    "Kedudukan 2D": second_label,
                    "2D": duo,
                    "Missing": missing,
                    "Kedudukan Digit 1st": first_index + 1,
                    "Digit 1st": first_digit,
                    "No Terhasil": generated,
                    "Bridge V1": bridge_v1.get(key, ""),
                    "Bridge V2": bridge_v2.get(key, ""),
                })
    all_candidates = pd.DataFrame(all_rows)
    selected_candidates = all_candidates[
        all_candidates["Kedudukan 2D"].apply(
            lambda value: any(
                position in [part.strip() for part in str(value).split("/")]
                for position in selected_second
            )
        )
        & all_candidates["Kedudukan Digit 1st"].isin(selected_first)
    ].copy() if not all_candidates.empty else all_candidates.copy()
    return {
        "second_audit": second_audit,
        "first_audit": first_audit,
        "joint_audit": joint_audit,
        "selected_second": selected_second,
        "selected_first": selected_first,
        "missing": current_missing,
        "selected": selected_candidates,
        "all": all_candidates,
    }


@st.cache_data(show_spinner=False)
def build_2d_route_signal(history, first, second, third, lookback=100):
    """Pilih laluan 2D semasa melalui padanan keadaan sejarah."""
    frame = history.reset_index(drop=True) if history is not None else pd.DataFrame()
    start = max(0, len(frame) - int(lookback) - 1)
    stop = max(0, len(frame) - 1)
    rows = []

    def occurrence_pairs(first_no, third_no):
        pool = _pad4(first_no) + _pad4(third_no)
        return sorted({
            "".join(sorted((pool[left], pool[right])))
            for left, right in combinations(range(len(pool)), 2)
        })

    def state_values(first_no, second_no, third_no):
        numbers = [_pad4(first_no), _pad4(second_no), _pad4(third_no)]
        return {
            "missing": 10 - len(set("".join(numbers))),
            "second_unique": len(set(numbers[1])),
            "first_unique": len(set(numbers[0])),
            "third_unique": len(set(numbers[2])),
            "repeat_prizes": sum(len(set(number)) < 4 for number in numbers),
            "second_double": int(len(set(numbers[1])) < 4),
        }

    for index in range(start, stop):
        source_first = _pad4(frame.iloc[index]["first"])
        source_second = _pad4(frame.iloc[index]["second"])
        source_third = _pad4(frame.iloc[index]["third"])
        source_numbers = [source_first, source_second, source_third]
        targets = {
            _key4(frame.iloc[index + 1][column])
            for column in ("first", "second", "third")
        }
        missing_digits = sorted(
            set("0123456789") - set("".join(source_numbers))
        )
        suffixes = occurrence_pairs(source_first, source_third)
        missing_keys, first_third_keys = set(), set()
        for left, right in combinations(range(4), 2):
            duo = source_second[left] + source_second[right]
            missing_keys.update(
                _key4(f"{duo}{missing}{first_digit}")
                for missing in missing_digits
                for first_digit in source_first
            )
            first_third_keys.update(_key4(f"{duo}{suffix}") for suffix in suffixes)
        missing_hit = bool(missing_keys & targets)
        first_third_hit = bool(first_third_keys & targets)
        row = state_values(source_first, source_second, source_third)
        row.update({
            "missing_hit": missing_hit,
            "first_third_hit": first_third_hit,
            "missing_exp": route_chance(missing_keys),
            "first_third_exp": route_chance(first_third_keys),
        })
        rows.append(row)

    current = state_values(first, second, third)
    state_groups = [
        ("missing", "second_unique"),
        ("missing", "repeat_prizes"),
        ("missing", "second_double"),
        ("missing", "first_unique", "third_unique"),
    ]
    votes = Counter()
    evidence = []
    for features in state_groups:
        matches = [
            row for row in rows
            if all(row[feature] == current[feature] for feature in features)
        ]
        if len(matches) < 3:
            continue
        missing_rate = sum(row["missing_hit"] for row in matches) / len(matches)
        first_third_rate = sum(
            row["first_third_hit"] for row in matches
        ) / len(matches)
        # Undi guna lift (hit / jangkaan liputan) supaya laluan yang calonnya
        # lebih banyak tidak menang hanya kerana liputan lebih besar.
        missing_lift = route_lift(matches, "missing_hit", "missing_exp")
        first_third_lift = route_lift(matches, "first_third_hit", "first_third_exp")
        if missing_lift > first_third_lift:
            vote = "2D + Missing"
        elif first_third_lift > missing_lift:
            vote = "2D + 1st & 3rd"
        else:
            vote = "Seimbang"
        votes[vote] += 1
        evidence.append({
            "Keadaan": " + ".join(features),
            "Padanan": len(matches),
            "2D + Missing %": round(missing_rate * 100, 1),
            "2D + 1st & 3rd %": round(first_third_rate * 100, 1),
            "Lift Missing": round(missing_lift, 2),
            "Lift 1st&3rd": round(first_third_lift, 2),
            "Signal": vote,
        })

    decisive = {
        name: count for name, count in votes.items() if name != "Seimbang"
    }
    if not decisive:
        signal = "Seimbang"
        support = 0
    else:
        best = max(decisive.values())
        leaders = [name for name, count in decisive.items() if count == best]
        signal = leaders[0] if len(leaders) == 1 else "Seimbang"
        support = best if len(leaders) == 1 else 0
    return {
        "signal": signal,
        "support": support,
        "tested_states": len(evidence),
        "evidence": pd.DataFrame(evidence),
    }


@st.cache_data(show_spinner=False)
def build_2d_first_third_pair_engine(history, first, second, third, lookback=100):
    """2D daripada 2nd + dua digit berdasarkan kemunculan sebenar 1st dan 3rd."""
    second_positions = list(combinations(range(4), 2))
    frame = history.reset_index(drop=True) if history is not None else pd.DataFrame()
    start = max(0, len(frame) - int(lookback) - 1)
    stop = max(0, len(frame) - 1)
    position_hits = Counter()
    transitions = 0

    def occurrence_pairs(first_no, third_no):
        pool = _pad4(first_no) + _pad4(third_no)
        return sorted({
            "".join(sorted((pool[left], pool[right])))
            for left, right in combinations(range(len(pool)), 2)
        })

    for index in range(start, stop):
        source_first = _pad4(frame.iloc[index]["first"])
        source_second = _pad4(frame.iloc[index]["second"])
        source_third = _pad4(frame.iloc[index]["third"])
        suffixes = occurrence_pairs(source_first, source_third)
        target_keys = {
            _key4(frame.iloc[index + 1][column])
            for column in ("first", "second", "third")
        }
        for left, right in second_positions:
            label = f"{left + 1}+{right + 1}"
            duo = source_second[left] + source_second[right]
            if any(_key4(f"{duo}{suffix}") in target_keys for suffix in suffixes):
                position_hits[label] += 1
        transitions += 1

    audit_df = pd.DataFrame([
        {
            "Kedudukan 2D": f"{left + 1}+{right + 1}",
            "Hit Draw": position_hits[f"{left + 1}+{right + 1}"],
            "Draw Diuji": transitions,
            "Hit Rate %": round(
                position_hits[f"{left + 1}+{right + 1}"] / transitions * 100, 1
            ) if transitions else 0,
        }
        for left, right in second_positions
    ]).sort_values(["Hit Draw", "Kedudukan 2D"], ascending=[False, True]).reset_index(drop=True)
    best_hits = int(audit_df["Hit Draw"].max()) if not audit_df.empty else 0
    selected_positions = audit_df.loc[
        audit_df["Hit Draw"].eq(best_hits), "Kedudukan 2D"
    ].astype(str).tolist()

    current_second = _pad4(second)
    suffixes = occurrence_pairs(first, third)
    pair_groups = []
    pair_group_lookup = {}
    for left, right in second_positions:
        label = f"{left + 1}+{right + 1}"
        duo = current_second[left] + current_second[right]
        duo_key = _pair_key(duo)
        if duo_key not in pair_group_lookup:
            pair_group_lookup[duo_key] = {"2D": duo, "Kedudukan": []}
            pair_groups.append(pair_group_lookup[duo_key])
        pair_group_lookup[duo_key]["Kedudukan"].append(label)

    rows = []
    for pair_group in pair_groups:
        duo = pair_group["2D"]
        label = " / ".join(dict.fromkeys(pair_group["Kedudukan"]))
        for suffix in suffixes:
            number = f"{duo}{suffix}"
            rows.append({
                "Kedudukan 2D": label,
                "2D": duo,
                "Pair 1st+3rd": suffix,
                "No Terhasil": number,
            })
    all_df = pd.DataFrame(rows)
    selected_df = all_df[
        all_df["Kedudukan 2D"].apply(
            lambda value: any(
                position in [part.strip() for part in str(value).split("/")]
                for position in selected_positions
            )
        )
    ].copy() if not all_df.empty else all_df.copy()
    return {
        "audit": audit_df,
        "selected_positions": selected_positions,
        "suffixes": suffixes,
        "selected": selected_df,
        "all": all_df,
    }


def _occurrence_pairs_two_prizes(left_prize, right_prize):
    """Pair digit mengikut kemunculan sebenar dalam dua hadiah."""
    pool = _pad4(left_prize) + _pad4(right_prize)
    return sorted({
        "".join(sorted((pool[left], pool[right])))
        for left, right in combinations(range(len(pool)), 2)
    })


def _position_pair_groups(number):
    """Enam kedudukan 2D; pair terbalik/berulang dipaparkan sekali."""
    groups, lookup = [], {}
    number = _pad4(number)
    for left, right in combinations(range(4), 2):
        label = f"{left + 1}+{right + 1}"
        duo = number[left] + number[right]
        duo_key = _pair_key(duo)
        if duo_key not in lookup:
            lookup[duo_key] = {"2D": duo, "Kedudukan": []}
            groups.append(lookup[duo_key])
        lookup[duo_key]["Kedudukan"].append(label)
    return groups


@st.cache_data(show_spinner=False)
def build_1st_missing_digit_engine(
    history, first, second, third, bridge_v1_df, bridge_v2_df, lookback=100
):
    """1st 2D + missing + digit daripada hadiah 2nd atau 3rd."""
    frame = history.reset_index(drop=True) if history is not None else pd.DataFrame()
    start = max(0, len(frame) - int(lookback) - 1)
    stop = max(0, len(frame) - 1)
    positions = list(combinations(range(4), 2))
    position_hits, source_hits, digit_hits, joint_hits = (
        Counter(), Counter(), Counter(), Counter()
    )
    transitions = 0

    for index in range(start, stop):
        source_first = _pad4(frame.iloc[index]["first"])
        source_second = _pad4(frame.iloc[index]["second"])
        source_third = _pad4(frame.iloc[index]["third"])
        source_numbers = [source_first, source_second, source_third]
        missing_digits = sorted(set("0123456789") - set("".join(source_numbers)))
        targets = {
            _key4(frame.iloc[index + 1][column])
            for column in ("first", "second", "third")
        }
        hit_positions, hit_sources, hit_digits = set(), set(), set()
        for left, right in positions:
            position = f"{left + 1}+{right + 1}"
            duo = source_first[left] + source_first[right]
            for source_name, source_number in (
                ("Digit 2nd", source_second), ("Digit 3rd", source_third)
            ):
                for digit_index, digit in enumerate(source_number, start=1):
                    hit = any(
                        _key4(f"{duo}{missing}{digit}") in targets
                        for missing in missing_digits
                    )
                    if hit:
                        joint_hits[(position, source_name, digit_index)] += 1
                        hit_positions.add(position)
                        hit_sources.add(source_name)
                        hit_digits.add((source_name, digit_index))
        for position in hit_positions:
            position_hits[position] += 1
        for source_name in hit_sources:
            source_hits[source_name] += 1
        for source_digit in hit_digits:
            digit_hits[source_digit] += 1
        transitions += 1

    position_audit = pd.DataFrame([{
        "Kedudukan 1st 2D": f"{left + 1}+{right + 1}",
        "Hit Draw": position_hits[f"{left + 1}+{right + 1}"],
        "Draw Diuji": transitions,
        "Hit Rate %": round(
            position_hits[f"{left + 1}+{right + 1}"] / transitions * 100, 1
        ) if transitions else 0,
    } for left, right in positions]).sort_values(
        ["Hit Draw", "Kedudukan 1st 2D"], ascending=[False, True]
    ).reset_index(drop=True)
    source_audit = pd.DataFrame([{
        "Sumber Digit": source_name,
        "Hit Draw": source_hits[source_name],
        "Draw Diuji": transitions,
        "Hit Rate %": round(source_hits[source_name] / transitions * 100, 1)
        if transitions else 0,
    } for source_name in ("Digit 2nd", "Digit 3rd")]).sort_values(
        ["Hit Draw", "Sumber Digit"], ascending=[False, True]
    ).reset_index(drop=True)
    digit_audit = pd.DataFrame([{
        "Sumber Digit": source_name,
        "Kedudukan Digit": digit_index,
        "Hit Draw": digit_hits[(source_name, digit_index)],
        "Draw Diuji": transitions,
        "Hit Rate %": round(
            digit_hits[(source_name, digit_index)] / transitions * 100, 1
        ) if transitions else 0,
    } for source_name in ("Digit 2nd", "Digit 3rd")
      for digit_index in range(1, 5)]).sort_values(
        ["Hit Draw", "Sumber Digit", "Kedudukan Digit"],
        ascending=[False, True, True],
    ).reset_index(drop=True)
    joint_audit = pd.DataFrame([{
        "Kedudukan 1st 2D": f"{left + 1}+{right + 1}",
        "Sumber Digit": source_name,
        "Kedudukan Digit": digit_index,
        "Hit Draw": joint_hits[(f"{left + 1}+{right + 1}", source_name, digit_index)],
        "Draw Diuji": transitions,
        "Hit Rate %": round(
            joint_hits[(f"{left + 1}+{right + 1}", source_name, digit_index)]
            / transitions * 100, 1
        ) if transitions else 0,
    } for left, right in positions
      for source_name in ("Digit 2nd", "Digit 3rd")
      for digit_index in range(1, 5)]).sort_values(
        ["Hit Draw", "Kedudukan 1st 2D", "Sumber Digit", "Kedudukan Digit"],
        ascending=[False, True, True, True],
    ).reset_index(drop=True)

    best_position = int(position_audit["Hit Draw"].max()) if not position_audit.empty else 0
    selected_positions = position_audit.loc[
        position_audit["Hit Draw"].eq(best_position), "Kedudukan 1st 2D"
    ].astype(str).tolist()
    best_source = int(source_audit["Hit Draw"].max()) if not source_audit.empty else 0
    selected_sources = source_audit.loc[
        source_audit["Hit Draw"].eq(best_source), "Sumber Digit"
    ].astype(str).tolist()
    selected_joint = joint_audit[
        joint_audit["Kedudukan 1st 2D"].isin(selected_positions)
        & joint_audit["Sumber Digit"].isin(selected_sources)
    ]
    best_joint = int(selected_joint["Hit Draw"].max()) if not selected_joint.empty else 0
    selected_digits = selected_joint.loc[
        selected_joint["Hit Draw"].eq(best_joint),
        ["Sumber Digit", "Kedudukan Digit"],
    ].drop_duplicates().to_dict("records")

    bridge_v1 = {
        _key4(number): _pad4(number)
        for number in bridge_v1_df.get("No", pd.Series(dtype=str)).astype(str)
    } if bridge_v1_df is not None and not bridge_v1_df.empty else {}
    bridge_v2 = {
        _key4(number): _pad4(number)
        for number in bridge_v2_df.get("No", pd.Series(dtype=str)).astype(str)
    } if bridge_v2_df is not None and not bridge_v2_df.empty else {}
    current_numbers = [_pad4(first), _pad4(second), _pad4(third)]
    current_missing = sorted(set("0123456789") - set("".join(current_numbers)))
    source_lookup = {"Digit 2nd": current_numbers[1], "Digit 3rd": current_numbers[2]}
    rows = []
    for group in _position_pair_groups(first):
        labels = " / ".join(dict.fromkeys(group["Kedudukan"]))
        for source_name, source_number in source_lookup.items():
            for digit_index, digit in enumerate(source_number, start=1):
                for missing in current_missing:
                    generated = f"{group['2D']}{missing}{digit}"
                    family = _key4(generated)
                    rows.append({
                        "Kedudukan 1st 2D": labels, "1st 2D": group["2D"],
                        "Missing": missing, "Sumber Digit": source_name,
                        "Kedudukan Digit": digit_index, "Digit": digit,
                        "No Terhasil": generated,
                        "Bridge V1": bridge_v1.get(family, ""),
                        "Bridge V2": bridge_v2.get(family, ""),
                    })
    all_df = pd.DataFrame(rows)
    selected_df = all_df[
        all_df["Kedudukan 1st 2D"].apply(
            lambda value: any(
                position in [part.strip() for part in str(value).split("/")]
                for position in selected_positions
            )
        )
        & all_df.apply(
            lambda row: any(
                row["Sumber Digit"] == item["Sumber Digit"]
                and int(row["Kedudukan Digit"]) == int(item["Kedudukan Digit"])
                for item in selected_digits
            ), axis=1,
        )
    ].copy() if not all_df.empty else all_df.copy()
    return {
        "position_audit": position_audit, "source_audit": source_audit,
        "digit_audit": digit_audit, "joint_audit": joint_audit,
        "selected_positions": selected_positions,
        "selected_sources": selected_sources, "selected_digits": selected_digits,
        "missing": current_missing, "selected": selected_df, "all": all_df,
    }


@st.cache_data(show_spinner=False)
def build_1st_second_third_pair_engine(history, first, second, third, lookback=100):
    """1st 2D + pair digit yang muncul dalam hadiah 2nd dan 3rd."""
    frame = history.reset_index(drop=True) if history is not None else pd.DataFrame()
    start = max(0, len(frame) - int(lookback) - 1)
    stop = max(0, len(frame) - 1)
    positions = list(combinations(range(4), 2))
    position_hits, transitions = Counter(), 0
    for index in range(start, stop):
        source_first = _pad4(frame.iloc[index]["first"])
        source_second = _pad4(frame.iloc[index]["second"])
        source_third = _pad4(frame.iloc[index]["third"])
        suffixes = _occurrence_pairs_two_prizes(source_second, source_third)
        targets = {
            _key4(frame.iloc[index + 1][column])
            for column in ("first", "second", "third")
        }
        for left, right in positions:
            label = f"{left + 1}+{right + 1}"
            duo = source_first[left] + source_first[right]
            if any(_key4(f"{duo}{suffix}") in targets for suffix in suffixes):
                position_hits[label] += 1
        transitions += 1
    audit_df = pd.DataFrame([{
        "Kedudukan 1st 2D": f"{left + 1}+{right + 1}",
        "Hit Draw": position_hits[f"{left + 1}+{right + 1}"],
        "Draw Diuji": transitions,
        "Hit Rate %": round(
            position_hits[f"{left + 1}+{right + 1}"] / transitions * 100, 1
        ) if transitions else 0,
    } for left, right in positions]).sort_values(
        ["Hit Draw", "Kedudukan 1st 2D"], ascending=[False, True]
    ).reset_index(drop=True)
    best_hits = int(audit_df["Hit Draw"].max()) if not audit_df.empty else 0
    selected_positions = audit_df.loc[
        audit_df["Hit Draw"].eq(best_hits), "Kedudukan 1st 2D"
    ].astype(str).tolist()
    suffixes = _occurrence_pairs_two_prizes(second, third)
    rows = []
    for group in _position_pair_groups(first):
        labels = " / ".join(dict.fromkeys(group["Kedudukan"]))
        for suffix in suffixes:
            rows.append({
                "Kedudukan 1st 2D": labels, "1st 2D": group["2D"],
                "Pair 2nd+3rd": suffix,
                "No Terhasil": f"{group['2D']}{suffix}",
            })
    all_df = pd.DataFrame(rows)
    selected_df = all_df[
        all_df["Kedudukan 1st 2D"].apply(
            lambda value: any(
                position in [part.strip() for part in str(value).split("/")]
                for position in selected_positions
            )
        )
    ].copy() if not all_df.empty else all_df.copy()
    return {
        "audit": audit_df, "selected_positions": selected_positions,
        "suffixes": suffixes, "selected": selected_df, "all": all_df,
    }


@st.cache_data(show_spinner=False)
def build_1st_route_signal(history, first, second, third, lookback=100):
    """Pilih V1 atau V2 bagi laluan 1st 2D mengikut keadaan sejarah semasa."""
    frame = history.reset_index(drop=True) if history is not None else pd.DataFrame()
    start = max(0, len(frame) - int(lookback) - 1)
    stop = max(0, len(frame) - 1)

    def state_values(first_no, second_no, third_no):
        numbers = [_pad4(first_no), _pad4(second_no), _pad4(third_no)]
        return {
            "missing": 10 - len(set("".join(numbers))),
            "first_unique": len(set(numbers[0])),
            "second_unique": len(set(numbers[1])),
            "third_unique": len(set(numbers[2])),
            "repeat_prizes": sum(len(set(number)) < 4 for number in numbers),
            "first_double": int(len(set(numbers[0])) < 4),
        }

    rows = []
    for index in range(start, stop):
        source_first = _pad4(frame.iloc[index]["first"])
        source_second = _pad4(frame.iloc[index]["second"])
        source_third = _pad4(frame.iloc[index]["third"])
        numbers = [source_first, source_second, source_third]
        missing = sorted(set("0123456789") - set("".join(numbers)))
        suffixes = _occurrence_pairs_two_prizes(source_second, source_third)
        targets = {
            _key4(frame.iloc[index + 1][column])
            for column in ("first", "second", "third")
        }
        missing_keys, second_third_keys = set(), set()
        for left, right in combinations(range(4), 2):
            duo = source_first[left] + source_first[right]
            missing_keys.update(
                _key4(f"{duo}{digit}{source_digit}")
                for digit in missing for source_digit in source_third
            )
            second_third_keys.update(_key4(f"{duo}{suffix}") for suffix in suffixes)
        missing_hit = bool(missing_keys & targets)
        second_third_hit = bool(second_third_keys & targets)
        row = state_values(*numbers)
        row.update({
            "missing_hit": missing_hit, "second_third_hit": second_third_hit,
            "missing_exp": route_chance(missing_keys),
            "second_third_exp": route_chance(second_third_keys),
        })
        rows.append(row)

    current = state_values(first, second, third)
    groups = [
        ("missing", "first_unique"), ("missing", "repeat_prizes"),
        ("missing", "first_double"),
        ("missing", "second_unique", "third_unique"),
    ]
    votes, evidence = Counter(), []
    for features in groups:
        matches = [
            row for row in rows
            if all(row[feature] == current[feature] for feature in features)
        ]
        if len(matches) < 3:
            continue
        v1_rate = sum(row["missing_hit"] for row in matches) / len(matches)
        v2_rate = sum(row["second_third_hit"] for row in matches) / len(matches)
        v1_lift = route_lift(matches, "missing_hit", "missing_exp")
        v2_lift = route_lift(matches, "second_third_hit", "second_third_exp")
        vote = "1st 2D + Missing" if v1_lift > v2_lift else (
            "1st 2D + 2nd & 3rd" if v2_lift > v1_lift else "Seimbang"
        )
        votes[vote] += 1
        evidence.append({
            "Keadaan": " + ".join(features), "Padanan": len(matches),
            "1st Missing %": round(v1_rate * 100, 1),
            "1st 2nd&3rd %": round(v2_rate * 100, 1), "Signal": vote,
        })
    decisive = {name: count for name, count in votes.items() if name != "Seimbang"}
    if not decisive:
        signal, support = "Seimbang", 0
    else:
        best = max(decisive.values())
        leaders = [name for name, count in decisive.items() if count == best]
        signal = leaders[0] if len(leaders) == 1 else "Seimbang"
        support = best if len(leaders) == 1 else 0
    return {
        "signal": signal, "support": support,
        "tested_states": len(evidence), "evidence": pd.DataFrame(evidence),
    }


@st.cache_data(show_spinner=False)
def build_3rd_missing_first_digit_engine(
    history, first, second, third, bridge_v1_df, bridge_v2_df, lookback=100
):
    """2D hadiah ketiga + missing + satu digit hadiah pertama."""
    frame = history.reset_index(drop=True) if history is not None else pd.DataFrame()
    start = max(0, len(frame) - int(lookback) - 1)
    stop = max(0, len(frame) - 1)
    position_hits, first_hits, joint_hits = Counter(), Counter(), Counter()
    transitions = 0
    positions = list(combinations(range(4), 2))

    for index in range(start, stop):
        source_first = _pad4(frame.iloc[index]["first"])
        source_third = _pad4(frame.iloc[index]["third"])
        source_numbers = [
            _pad4(frame.iloc[index][column])
            for column in ("first", "second", "third")
        ]
        missing_digits = sorted(set("0123456789") - set("".join(source_numbers)))
        targets = {
            _key4(frame.iloc[index + 1][column])
            for column in ("first", "second", "third")
        }
        hit_positions, hit_first = set(), set()
        for left, right in positions:
            label = f"{left + 1}+{right + 1}"
            duo = source_third[left] + source_third[right]
            for first_index, first_digit in enumerate(source_first, start=1):
                hit = any(
                    _key4(f"{duo}{missing}{first_digit}") in targets
                    for missing in missing_digits
                )
                if hit:
                    joint_hits[(label, first_index)] += 1
                    hit_positions.add(label)
                    hit_first.add(first_index)
        for label in hit_positions:
            position_hits[label] += 1
        for first_index in hit_first:
            first_hits[first_index] += 1
        transitions += 1

    position_audit = pd.DataFrame([{
        "Kedudukan 3rd 2D": f"{left + 1}+{right + 1}",
        "Hit Draw": position_hits[f"{left + 1}+{right + 1}"],
        "Draw Diuji": transitions,
        "Hit Rate %": round(position_hits[f"{left + 1}+{right + 1}"] / transitions * 100, 1)
        if transitions else 0,
    } for left, right in positions]).sort_values(
        ["Hit Draw", "Kedudukan 3rd 2D"], ascending=[False, True]
    ).reset_index(drop=True)
    first_audit = pd.DataFrame([{
        "Kedudukan Digit 1st": position,
        "Hit Draw": first_hits[position],
        "Draw Diuji": transitions,
        "Hit Rate %": round(first_hits[position] / transitions * 100, 1)
        if transitions else 0,
    } for position in range(1, 5)]).sort_values(
        ["Hit Draw", "Kedudukan Digit 1st"], ascending=[False, True]
    ).reset_index(drop=True)
    joint_audit = pd.DataFrame([{
        "Kedudukan 3rd 2D": f"{left + 1}+{right + 1}",
        "Kedudukan Digit 1st": first_position,
        "Hit Draw": joint_hits[(f"{left + 1}+{right + 1}", first_position)],
        "Draw Diuji": transitions,
        "Hit Rate %": round(
            joint_hits[(f"{left + 1}+{right + 1}", first_position)] / transitions * 100, 1
        ) if transitions else 0,
    } for left, right in positions for first_position in range(1, 5)]).sort_values(
        ["Hit Draw", "Kedudukan 3rd 2D", "Kedudukan Digit 1st"],
        ascending=[False, True, True],
    ).reset_index(drop=True)

    best_position = int(position_audit["Hit Draw"].max()) if not position_audit.empty else 0
    best_first = int(first_audit["Hit Draw"].max()) if not first_audit.empty else 0
    selected_positions = position_audit.loc[
        position_audit["Hit Draw"].eq(best_position), "Kedudukan 3rd 2D"
    ].astype(str).tolist()
    selected_first = first_audit.loc[
        first_audit["Hit Draw"].eq(best_first), "Kedudukan Digit 1st"
    ].astype(int).tolist()

    current_first, current_third = _pad4(first), _pad4(third)
    current_missing = sorted(
        set("0123456789") - set(_pad4(first) + _pad4(second) + current_third)
    )
    v1 = {
        _key4(number): _pad4(number)
        for number in bridge_v1_df.get("No", pd.Series(dtype=str)).astype(str)
    } if bridge_v1_df is not None and not bridge_v1_df.empty else {}
    v2 = {
        _key4(number): _pad4(number)
        for number in bridge_v2_df.get("No", pd.Series(dtype=str)).astype(str)
    } if bridge_v2_df is not None and not bridge_v2_df.empty else {}
    rows = []
    for group in _position_pair_groups(current_third):
        label = " / ".join(group["Kedudukan"])
        for first_index, first_digit in enumerate(current_first, start=1):
            for missing in current_missing:
                generated = f"{group['2D']}{missing}{first_digit}"
                key = _key4(generated)
                rows.append({
                    "Kedudukan 3rd 2D": label, "2D": group["2D"],
                    "Missing": missing, "Kedudukan Digit 1st": first_index,
                    "Digit 1st": first_digit, "No Terhasil": generated,
                    "Bridge V1": v1.get(key, ""), "Bridge V2": v2.get(key, ""),
                })
    all_df = pd.DataFrame(rows)
    selected_df = all_df[
        all_df["Kedudukan 3rd 2D"].apply(
            lambda value: any(
                position in [part.strip() for part in str(value).split("/")]
                for position in selected_positions
            )
        ) & all_df["Kedudukan Digit 1st"].isin(selected_first)
    ].copy() if not all_df.empty else all_df.copy()
    return {
        "position_audit": position_audit, "first_audit": first_audit,
        "joint_audit": joint_audit, "selected_positions": selected_positions,
        "selected_first": selected_first, "missing": current_missing,
        "selected": selected_df, "all": all_df,
    }


@st.cache_data(show_spinner=False)
def build_3rd_first_second_pair_engine(history, first, second, third, lookback=100):
    """2D hadiah ketiga + dua digit daripada hadiah pertama dan kedua."""
    frame = history.reset_index(drop=True) if history is not None else pd.DataFrame()
    start = max(0, len(frame) - int(lookback) - 1)
    stop = max(0, len(frame) - 1)
    position_hits, transitions = Counter(), 0
    positions = list(combinations(range(4), 2))
    for index in range(start, stop):
        source_first = _pad4(frame.iloc[index]["first"])
        source_second = _pad4(frame.iloc[index]["second"])
        source_third = _pad4(frame.iloc[index]["third"])
        suffixes = _occurrence_pairs_two_prizes(source_first, source_second)
        targets = {
            _key4(frame.iloc[index + 1][column])
            for column in ("first", "second", "third")
        }
        for left, right in positions:
            label = f"{left + 1}+{right + 1}"
            duo = source_third[left] + source_third[right]
            if any(_key4(f"{duo}{suffix}") in targets for suffix in suffixes):
                position_hits[label] += 1
        transitions += 1
    audit_df = pd.DataFrame([{
        "Kedudukan 3rd 2D": f"{left + 1}+{right + 1}",
        "Hit Draw": position_hits[f"{left + 1}+{right + 1}"],
        "Draw Diuji": transitions,
        "Hit Rate %": round(position_hits[f"{left + 1}+{right + 1}"] / transitions * 100, 1)
        if transitions else 0,
    } for left, right in positions]).sort_values(
        ["Hit Draw", "Kedudukan 3rd 2D"], ascending=[False, True]
    ).reset_index(drop=True)
    best_hits = int(audit_df["Hit Draw"].max()) if not audit_df.empty else 0
    selected_positions = audit_df.loc[
        audit_df["Hit Draw"].eq(best_hits), "Kedudukan 3rd 2D"
    ].astype(str).tolist()
    suffixes = _occurrence_pairs_two_prizes(first, second)
    rows = []
    for group in _position_pair_groups(third):
        label = " / ".join(group["Kedudukan"])
        for suffix in suffixes:
            rows.append({
                "Kedudukan 3rd 2D": label, "2D": group["2D"],
                "Pair 1st+2nd": suffix,
                "No Terhasil": f"{group['2D']}{suffix}",
            })
    all_df = pd.DataFrame(rows)
    selected_df = all_df[
        all_df["Kedudukan 3rd 2D"].apply(
            lambda value: any(
                position in [part.strip() for part in str(value).split("/")]
                for position in selected_positions
            )
        )
    ].copy() if not all_df.empty else all_df.copy()
    return {
        "audit": audit_df, "selected_positions": selected_positions,
        "suffixes": suffixes, "selected": selected_df, "all": all_df,
    }


@st.cache_data(show_spinner=False)
def build_3rd_route_signal(history, first, second, third, lookback=100):
    """Pilih antara dua laluan 3rd sahaja; laluan 2nd tidak disentuh."""
    frame = history.reset_index(drop=True) if history is not None else pd.DataFrame()
    start = max(0, len(frame) - int(lookback) - 1)
    stop = max(0, len(frame) - 1)
    rows = []

    def state_values(first_no, second_no, third_no):
        numbers = [_pad4(first_no), _pad4(second_no), _pad4(third_no)]
        return {
            "missing": 10 - len(set("".join(numbers))),
            "first_unique": len(set(numbers[0])),
            "second_unique": len(set(numbers[1])),
            "third_unique": len(set(numbers[2])),
            "repeat_prizes": sum(len(set(number)) < 4 for number in numbers),
            "third_double": int(len(set(numbers[2])) < 4),
        }

    for index in range(start, stop):
        source_first = _pad4(frame.iloc[index]["first"])
        source_second = _pad4(frame.iloc[index]["second"])
        source_third = _pad4(frame.iloc[index]["third"])
        numbers = [source_first, source_second, source_third]
        targets = {
            _key4(frame.iloc[index + 1][column])
            for column in ("first", "second", "third")
        }
        missing = sorted(set("0123456789") - set("".join(numbers)))
        suffixes = _occurrence_pairs_two_prizes(source_first, source_second)
        missing_keys, first_second_keys = set(), set()
        for left, right in combinations(range(4), 2):
            duo = source_third[left] + source_third[right]
            missing_keys.update(
                _key4(f"{duo}{digit}{first_digit}")
                for digit in missing for first_digit in source_first
            )
            first_second_keys.update(_key4(f"{duo}{suffix}") for suffix in suffixes)
        missing_hit = bool(missing_keys & targets)
        first_second_hit = bool(first_second_keys & targets)
        row = state_values(*numbers)
        row.update({
            "missing_hit": missing_hit, "first_second_hit": first_second_hit,
            "missing_exp": route_chance(missing_keys),
            "first_second_exp": route_chance(first_second_keys),
        })
        rows.append(row)

    current = state_values(first, second, third)
    groups = [
        ("missing", "third_unique"),
        ("missing", "repeat_prizes"),
        ("missing", "third_double"),
        ("missing", "first_unique", "second_unique"),
    ]
    votes, evidence = Counter(), []
    for features in groups:
        matches = [
            row for row in rows
            if all(row[feature] == current[feature] for feature in features)
        ]
        if len(matches) < 3:
            continue
        missing_rate = sum(row["missing_hit"] for row in matches) / len(matches)
        first_second_rate = sum(row["first_second_hit"] for row in matches) / len(matches)
        missing_lift = route_lift(matches, "missing_hit", "missing_exp")
        first_second_lift = route_lift(matches, "first_second_hit", "first_second_exp")
        if missing_lift > first_second_lift:
            vote = "3rd 2D + Missing"
        elif first_second_lift > missing_lift:
            vote = "3rd 2D + 1st & 2nd"
        else:
            vote = "Seimbang"
        votes[vote] += 1
        evidence.append({
            "Keadaan": " + ".join(features), "Padanan": len(matches),
            "3rd 2D + Missing %": round(missing_rate * 100, 1),
            "3rd 2D + 1st & 2nd %": round(first_second_rate * 100, 1),
            "Signal": vote,
        })
    decisive = {name: count for name, count in votes.items() if name != "Seimbang"}
    if not decisive:
        signal, support = "Seimbang", 0
    else:
        best = max(decisive.values())
        leaders = [name for name, count in decisive.items() if count == best]
        signal = leaders[0] if len(leaders) == 1 else "Seimbang"
        support = best if len(leaders) == 1 else 0
    return {
        "signal": signal, "support": support,
        "tested_states": len(evidence), "evidence": pd.DataFrame(evidence),
    }


APP_DIR = Path(__file__).resolve().parent
LOCAL_DATA = APP_DIR / "TotoHistoryAll.xlsx"
GITHUB_OWNER = "wazley-hub"
GITHUB_REPO = "toto-predictor-lite"
GITHUB_BRANCH = "main"
GITHUB_DATA_PATH = "TotoHistoryAll.xlsx"
GITHUB_CONTENTS_API = (
    f"https://api.github.com/repos/{GITHUB_OWNER}/{GITHUB_REPO}/contents/"
    f"{GITHUB_DATA_PATH}"
)


st.set_page_config(page_title="Toto Predictor", page_icon="🎯", layout="wide")
st.markdown(
    """
    <style>
    :root {--lite-ink:#172b4d; --lite-muted:#64748b; --lite-line:#334155;
           --lite-blue:#1769e0; --lite-cyan:#08a6b5; --lite-bg:#f4f7fb;}
    .stApp {background:#ffffff !important; color:var(--lite-ink);}
    [data-testid="stHeader"] {background:#ffffff !important;}
    [data-testid="stToolbar"] {right:1rem;}
    .block-container {padding-top:3.2rem !important; padding-bottom:4rem; max-width:1320px;}
    h1,h2,h3,h4 {color:var(--lite-ink) !important; letter-spacing:-.025em; font-weight:750;}
    h1 {font-size:2.15rem !important;} h2 {font-size:1.5rem !important; margin-top:.45rem;}
    h3 {font-size:1.12rem !important;}
    p, label, [data-testid="stCaptionContainer"], [data-testid="stMarkdownContainer"] p {color:var(--lite-muted);}
    [data-testid="stMetric"] {background:#fff; border:2px solid #263445; border-radius:17px;
      padding:17px 19px; min-height:112px; box-shadow:0 5px 18px rgba(28,54,91,.055);}
    [data-testid="stMetricLabel"] {color:#64748b !important; font-size:.82rem; font-weight:600;}
    [data-testid="stMetricValue"] {color:#173b70 !important; font-weight:800;}
    [data-testid="stMetricDelta"] {font-size:.78rem;}
    [data-testid="stExpander"] {background:#fff; border:1.5px solid #475569; border-radius:14px;
      box-shadow:0 3px 12px rgba(28,54,91,.035);}
    [data-testid="stExpander"] summary {color:var(--lite-ink); font-weight:650;}
    .stButton > button, .stDownloadButton > button {border-radius:11px; border:1px solid #1769e0;
      background:linear-gradient(100deg,#1769e0,#078eae); color:#fff; font-weight:700;
      min-height:2.65rem; padding:.45rem 1.05rem; transition:all .18s ease;}
    .stButton > button:hover, .stDownloadButton > button:hover {border-color:#0c559f; color:#fff;
      box-shadow:0 7px 18px rgba(23,105,224,.18); transform:translateY(-1px);}
    .stButton > button[kind="secondary"] {background:#fff; color:#1769e0; border:1px solid #cbd9eb;}
    [data-testid="stTextInput"] input, [data-testid="stNumberInput"] input,
    [data-testid="stSelectbox"] div[data-baseweb="select"] > div,
    [data-testid="stDateInput"] input {background:#fff !important; color:#172b4d !important;
      border-color:#d6dfeb !important; border-radius:10px;}
    [data-testid="stDataFrame"] {border:1.5px solid #475569; border-radius:12px; overflow:hidden;}
    [data-testid="stCode"] {background:#f8fafc; border:1.5px solid #475569; border-radius:12px;}
    [data-testid="stAlert"] {border-radius:12px;}
    hr {border-color:#e4eaf2; margin:1.55rem 0;}
    [data-testid="stSidebar"] {background:#fff; border-right:1px solid var(--lite-line);}
    [data-testid="stSidebar"] * {color:var(--lite-ink);}
    #MainMenu, footer {visibility:hidden;}
    /* High-contrast readability overrides */
    .stApp, .stApp [data-testid="stAppViewContainer"],
    .stApp [data-testid="stMain"] {color:#101828 !important;}
    .stApp p, .stApp li, .stApp label, .stApp small,
    .stApp [data-testid="stMarkdownContainer"],
    .stApp [data-testid="stMarkdownContainer"] p,
    .stApp [data-testid="stCaptionContainer"],
    .stApp [data-testid="stWidgetLabel"] p,
    .stApp [data-testid="stExpander"] summary,
    .stApp [data-testid="stDataFrame"] * {color:#182433 !important;}
    .stApp h1, .stApp h2, .stApp h3, .stApp h4,
    .stApp [data-testid="stSubheader"] {color:#102a43 !important;}
    [data-testid="stMetricLabel"] * {color:#334155 !important; opacity:1 !important;}
    [data-testid="stMetricValue"] *, [data-testid="stMetricValue"] {
      color:#102a43 !important; opacity:1 !important; font-weight:850 !important;}
    [data-testid="stTextInput"] input, [data-testid="stNumberInput"] input,
    [data-testid="stDateInput"] input {color:#101828 !important; -webkit-text-fill-color:#101828 !important;
      font-weight:650 !important; caret-color:#1769e0 !important;}
    [data-testid="stSelectbox"] *, [data-testid="stMultiSelect"] * {
      color:#172b4d !important;}
    .stButton > button, .stDownloadButton > button,
    [data-testid="stBaseButton-primary"],
    [data-testid="stBaseButton-primary"] * {
      color:#ffffff !important; -webkit-text-fill-color:#ffffff !important;
      font-weight:800 !important; opacity:1 !important;}
    .stButton > button[kind="secondary"],
    .stButton > button[kind="secondary"] * {
      color:#124b91 !important; -webkit-text-fill-color:#124b91 !important;}
    [data-testid="stExpander"] summary *,
    [data-testid="stExpander"] summary svg {color:#172b4d !important; fill:#172b4d !important;}
    [data-testid="stDataFrame"] {color:#172b4d !important;}
    [data-testid="stAlert"] * {color:#182433 !important;}
    [data-testid="stCode"] pre, [data-testid="stCode"] code {color:#182433 !important;}
    @media(max-width:700px) {.block-container{padding:4.5rem .8rem 3rem !important;}
      .lite-hero{padding:22px 19px; margin-top:.25rem}.lite-title{font-size:1.65rem}}

    /* V4: stronger outlines and readable contrast across the whole app */
    :root {
      --lite-ink:#101828;
      --lite-muted:#344054;
      --lite-line:#344054;
    }
    .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
      background:#ffffff !important;
      color:#101828 !important;
    }
    [data-testid="stAppViewContainer"],
    [data-testid="stMain"],
    [data-testid="stMainBlockContainer"] {
      background:#ffffff !important;
    }
    /* Clearly separated cards and sections */
    [data-testid="stMetric"],
    [data-testid="stExpander"],
    [data-testid="stDataFrame"],
    [data-testid="stTable"],
    [data-testid="stCode"],
    [data-testid="stVerticalBlockBorderWrapper"],
    [data-testid="stForm"] {
      border:2px solid #344054 !important;
      border-radius:14px !important;
      background:#ffffff !important;
      box-shadow:0 2px 7px rgba(16,24,40,.07) !important;
    }
    [data-testid="stMetric"] {padding:17px 19px !important;}
    [data-testid="stExpander"] {overflow:hidden;}
    [data-testid="stExpander"] summary {background:#fff !important;}
    /* Strong, dark text */
    .stApp h1,.stApp h2,.stApp h3,.stApp h4,
    .stApp p,.stApp li,.stApp label,.stApp small,
    .stApp [data-testid="stMarkdownContainer"],
    .stApp [data-testid="stMarkdownContainer"] *,
    .stApp [data-testid="stCaptionContainer"],
    .stApp [data-testid="stWidgetLabel"] *,
    [data-testid="stMetricLabel"] *,
    [data-testid="stMetricValue"] *,
    [data-testid="stExpander"] summary,
    [data-testid="stExpander"] summary * {
      color:#101828 !important;
      opacity:1 !important;
    }
    [data-testid="stMetricValue"] * {
      color:#102a43 !important;
      font-weight:850 !important;
    }
    /* Inputs and dropdowns: visible dark border */
    [data-testid="stTextInput"] input,
    [data-testid="stNumberInput"] input,
    [data-testid="stDateInput"] input,
    [data-testid="stSelectbox"] [role="combobox"],
    [data-testid="stMultiSelect"] [role="combobox"],
    [data-testid="stTextArea"] textarea {
      background:#fff !important;
      color:#101828 !important;
      -webkit-text-fill-color:#101828 !important;
      border:2px solid #475467 !important;
      border-radius:9px !important;
      box-shadow:none !important;
      opacity:1 !important;
    }
    [data-testid="stTextInput"] input::placeholder,
    [data-testid="stNumberInput"] input::placeholder,
    [data-testid="stTextArea"] textarea::placeholder {
      color:#667085 !important;
      -webkit-text-fill-color:#667085 !important;
      opacity:1 !important;
    }
    /* Primary Generate button and all action buttons */
    .stButton > button,
    .stDownloadButton > button,
    [data-testid="stBaseButton-primary"] {
      background:#1457c5 !important;
      border:2px solid #0b2f70 !important;
      border-radius:10px !important;
      color:#fff !important;
      -webkit-text-fill-color:#fff !important;
      font-weight:800 !important;
      opacity:1 !important;
      min-height:44px !important;
      box-shadow:0 2px 5px rgba(16,24,40,.18) !important;
    }
    .stButton > button *,
    .stDownloadButton > button *,
    [data-testid="stBaseButton-primary"] * {
      color:#fff !important;
      -webkit-text-fill-color:#fff !important;
      opacity:1 !important;
    }
    .stButton > button:hover,
    .stDownloadButton > button:hover {
      background:#0b3f99 !important;
      border-color:#071f4a !important;
    }
    .stButton > button[kind="secondary"] {
      background:#fff !important;
      border:2px solid #344054 !important;
      color:#102a43 !important;
      -webkit-text-fill-color:#102a43 !important;
    }
    /* Table text and separators */
    [data-testid="stDataFrame"] * {
      color:#101828 !important;
    }
    [data-testid="stDataFrame"] canvas {
      border-color:#344054 !important;
    }
    hr {border-top:2px solid #c2cad5 !important;}
    @media(max-width:700px) {
      [data-testid="stMetric"],[data-testid="stExpander"],
      [data-testid="stVerticalBlockBorderWrapper"] {
        border-width:2px !important;
      }
    }


    /* V30: one clean outline per expander; remove nested frames/tables */
    [data-testid="stExpander"] [data-testid="stDataFrame"],
    [data-testid="stExpander"] [data-testid="stTable"],
    [data-testid="stExpander"] [data-testid="stCode"],
    [data-testid="stExpander"] [data-testid="stVerticalBlockBorderWrapper"],
    [data-testid="stExpander"] [data-testid="stForm"] {
      border:0 !important;
      box-shadow:none !important;
      border-radius:0 !important;
      background:transparent !important;
    }
    [data-testid="stExpander"] [data-testid="stDataFrame"] {
      overflow:visible !important;
    }



    /* V32: flatten the three backtest panels inside the main Backtest card */
    .st-key-lite_backtest_panels [data-testid="stExpander"] {
      border:0 !important;
      border-radius:0 !important;
      box-shadow:none !important;
      background:transparent !important;
      overflow:visible !important;
    }
    .st-key-lite_backtest_panels [data-testid="stExpander"] summary {
      background:#f8fafc !important;
      border:0 !important;
      border-bottom:1px solid #e2e8f0 !important;
      border-radius:0 !important;
      padding:13px 8px !important;
    }
    .st-key-lite_backtest_panels [data-testid="stDataFrame"],
    .st-key-lite_backtest_panels [data-testid="stDataFrame"] canvas {
      border:0 !important;
      outline:0 !important;
      box-shadow:none !important;
      border-radius:0 !important;
    }
    .st-key-lite_backtest_panels [data-testid="stDataFrame"] {
      background:transparent !important;
      margin-top:8px !important;
    }
    .st-key-lite_backtest_panels [data-testid="stExpander"] [data-testid="stVerticalBlockBorderWrapper"],
    .st-key-lite_backtest_panels [data-testid="stExpander"] [data-testid="stDataFrame"],
    .st-key-lite_backtest_panels [data-testid="stExpander"] [data-testid="stTable"],
    .st-key-lite_backtest_panels [data-testid="stExpander"] [data-testid="stElementContainer"] {
      border:0 !important;
      outline:0 !important;
      box-shadow:none !important;
      background:transparent !important;
      border-radius:0 !important;
    }
    .st-key-lite_backtest_panels [data-testid="stExpander"] [data-testid="stDataFrame"] {
      padding:0 !important;
      margin:0 !important;
    }

    /* V13: clean white page background */
    /* V5: one unified, premium latest-results card */
    .latest-result-card {
      background:#ffffff;
      border:2px solid #263445;
      border-radius:18px;
      overflow:hidden;
      margin:0 0 1.15rem 0;
      box-shadow:0 5px 18px rgba(16,24,40,.09);
    }
    .latest-result-heading {
      display:flex;
      flex-direction:column;
      align-items:flex-start;
      justify-content:center;
      gap:6px;
      padding:15px 20px;
      background:#eaf2fc;
      border-bottom:2px solid #344054;
    }
    .latest-result-meta {
      display:flex;
      flex-wrap:wrap;
      align-items:center;
      gap:5px 16px;
      min-width:0;
    }
    .latest-result-heading strong {
      color:#102a43;
      font-size:1.08rem;
      font-weight:850;
      letter-spacing:-.01em;
    }
    .latest-result-drawno {
      color:#344054;
      font-size:.86rem;
      font-weight:700;
      white-space:nowrap;
    }
    .latest-result-date {
      color:#344054;
      font-size:.86rem;
      font-weight:700;
      white-space:nowrap;
    }
    .latest-result-grid {
      display:grid;
      grid-template-columns:repeat(3,minmax(0,1fr));
      gap:0;
    }
    .latest-result-item {
      min-width:0;
      padding:20px 18px 22px;
      background:#fff;
      border-right:1.5px solid #98a2b3;
    }
    .latest-result-item:last-child {border-right:0;}
    .latest-result-label {
      display:block;
      color:#475467;
      font-size:.78rem;
      font-weight:800;
      letter-spacing:.055em;
      text-transform:uppercase;
      margin-bottom:10px;
    }
    .latest-result-number {
      display:block;
      color:#102a43;
      font-size:clamp(1.55rem,2.4vw,2.05rem);
      line-height:1.12;
      font-weight:900;
      letter-spacing:.025em;
      font-variant-numeric:tabular-nums;
      white-space:nowrap;
    }
    .latest-result-item.is-draw {background:#f7f9fc;}
    .latest-result-item.is-first {
      background:#eef6ff;
      box-shadow:inset 0 4px 0 #1769e0;
    }
    .latest-result-item.is-first .latest-result-number {color:#0754b8;}
    .latest-result-item.is-second {box-shadow:inset 0 4px 0 #08a6b5;}
    .latest-result-item.is-third {box-shadow:inset 0 4px 0 #64748b;}
    @media(max-width:700px) {
      .latest-result-heading {align-items:flex-start;flex-direction:column;gap:6px;padding:13px 15px;}
      .latest-result-meta {gap:4px 12px;}
      .latest-result-grid {grid-template-columns:minmax(0,1fr);}
      .latest-result-item {
        display:flex;
        align-items:center;
        justify-content:space-between;
        gap:14px;
        padding:13px 15px;
        border-right:0;
        border-bottom:1px solid #98a2b3;
      }
      .latest-result-item:last-child {border-bottom:0;}
      .latest-result-label {margin:0;font-size:.76rem;}
      .latest-result-number {font-size:1.55rem;}
    }

    /* V21: one consistent style for every action button */
    .stButton > button,
    .stDownloadButton > button,
    [data-testid="stBaseButton-primary"],
    [data-testid="stBaseButton-secondary"] {
      box-sizing:border-box !important;
      min-height:44px !important;
      height:44px !important;
      padding:0 16px !important;
      border:2px solid #0b2f70 !important;
      border-radius:10px !important;
      background:#1457c5 !important;
      color:#ffffff !important;
      -webkit-text-fill-color:#ffffff !important;
      font-family:'Source Sans Pro', sans-serif !important;
      font-size:15px !important;
      font-weight:700 !important;
      line-height:1.2 !important;
      letter-spacing:0 !important;
      box-shadow:0 2px 5px rgba(16,24,40,.18) !important;
      opacity:1 !important;
      transition:background .15s ease,border-color .15s ease,box-shadow .15s ease !important;
    }
    .stButton > button *,
    .stDownloadButton > button *,
    [data-testid="stBaseButton-primary"] *,
    [data-testid="stBaseButton-secondary"] * {
      color:#ffffff !important;
      -webkit-text-fill-color:#ffffff !important;
      font-family:'Source Sans Pro', sans-serif !important;
      font-size:15px !important;
      font-weight:700 !important;
      line-height:1.2 !important;
      opacity:1 !important;
    }
    .stButton > button:hover,
    .stDownloadButton > button:hover,
    [data-testid="stBaseButton-primary"]:hover,
    [data-testid="stBaseButton-secondary"]:hover {
      background:#0b3f99 !important;
      border-color:#071f4a !important;
      color:#ffffff !important;
      box-shadow:0 3px 8px rgba(16,24,40,.2) !important;
      transform:none !important;
    }
    .stButton > button:focus,
    .stDownloadButton > button:focus {
      outline:2px solid #8bbcff !important;
      outline-offset:2px !important;
    }

    /* V22: neutral, understated Generate button and consistent left alignment */
    div[data-testid="stButton"] {
      display:flex !important;
      justify-content:flex-start !important;
      align-items:flex-start !important;
      align-self:flex-start !important;
      width:100% !important;
      margin:0 !important;
      padding:0 !important;
    }
    div[data-testid="stButton"] > button {
      margin-left:0 !important;
      align-self:flex-start !important;
      background:#ffffff !important;
      color:#243447 !important;
      -webkit-text-fill-color:#243447 !important;
      border:1.5px solid #64748b !important;
      box-shadow:none !important;
    }
    div[data-testid="stButton"] > button * {
      color:#243447 !important;
      -webkit-text-fill-color:#243447 !important;
    }
    div[data-testid="stButton"] > button:hover {
      background:#f3f6fa !important;
      border-color:#334155 !important;
      box-shadow:none !important;
    }
    /* V31: neutral Download Backtest Excel button, matching Generate */
    div[data-testid="stDownloadButton"] > button {
      background:#ffffff !important;
      color:#243447 !important;
      -webkit-text-fill-color:#243447 !important;
      border:1.5px solid #64748b !important;
      box-shadow:none !important;
    }
    div[data-testid="stDownloadButton"] > button * {
      color:#243447 !important;
      -webkit-text-fill-color:#243447 !important;
    }
    div[data-testid="stDownloadButton"] > button:hover {
      background:#f3f6fa !important;
      border-color:#334155 !important;
      box-shadow:none !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def pad4(value):
    try:
        if pd.isna(value):
            return "0000"
    except Exception:
        pass
    text = str(value).strip()
    if text.endswith(".0"):
        text = text[:-2]
    return text.zfill(4)[-4:]


def family4(value):
    return "".join(sorted(pad4(value)))


def normalize_history(df):
    aliases = {
        "DrawNo": "draw_no",
        "DrawDate": "draw_date",
        "1stPrizeNo": "first",
        "2ndPrizeNo": "second",
        "3rdPrizeNo": "third",
    }
    missing = [column for column in aliases if column not in df.columns]
    if missing:
        raise ValueError("Format data tidak lengkap.")
    out = df[list(aliases)].rename(columns=aliases).copy()
    for column in ("first", "second", "third"):
        out[column] = out[column].map(pad4)
    return out.reset_index(drop=True)


def get_secret(name):
    try:
        return str(st.secrets.get(name, "")).strip()
    except Exception:
        return ""


def github_headers(token=""):
    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def fetch_github_workbook(token=""):
    response = requests.get(
        GITHUB_CONTENTS_API,
        params={"ref": GITHUB_BRANCH},
        headers=github_headers(token),
        timeout=15,
    )
    response.raise_for_status()
    payload = response.json()
    encoded = str(payload.get("content", "")).replace("\n", "")
    if not encoded:
        raise RuntimeError("Kandungan fail GitHub tidak dapat dibaca.")
    return base64.b64decode(encoded), str(payload.get("sha", ""))


@st.cache_data(ttl=60, show_spinner=False)
def load_history():
    try:
        workbook_bytes, _ = fetch_github_workbook(get_secret("LITE_GITHUB_TOKEN"))
        return (
            normalize_history(pd.read_excel(BytesIO(workbook_bytes))),
            "GitHub Toto Predictor Lite",
        )
    except Exception:
        if not LOCAL_DATA.exists():
            raise RuntimeError("Data GitHub tidak dapat dibaca dan fail fallback tiada.")
        return normalize_history(pd.read_excel(LOCAL_DATA)), "Fail fallback (read-only)"


def validate_update(raw_df, draw_no, draw_date, first, second, third):
    values = (first, second, third)
    if not draw_no.isdigit():
        return "Draw No mesti mengandungi nombor sahaja."
    if not draw_date.isdigit() or len(draw_date) != 8:
        return "Tarikh mesti dalam format YYYYMMDD, contohnya 20260725."
    try:
        datetime.strptime(draw_date, "%Y%m%d")
    except ValueError:
        return "Tarikh tidak sah."
    if not all(value.isdigit() and len(value) == 4 for value in values):
        return "1st, 2nd dan 3rd Prize mesti tepat empat digit."

    existing_draws = raw_df["DrawNo"].astype(str).str.replace(r"\.0$", "", regex=True)
    if draw_no in set(existing_draws):
        return f"Draw {draw_no} sudah wujud. Kemas kini dibatalkan."

    dates = pd.to_numeric(raw_df["DrawDate"], errors="coerce").dropna()
    if not dates.empty and int(draw_date) <= int(dates.max()):
        return "Tarikh baharu mesti selepas tarikh keputusan terakhir."
    return ""


def update_github_history(draw_no, draw_date, first, second, third):
    token = get_secret("LITE_GITHUB_TOKEN")
    if not token:
        raise RuntimeError("LITE_GITHUB_TOKEN belum ditetapkan dalam Streamlit Secrets.")

    workbook_bytes, current_sha = fetch_github_workbook(token)
    raw_df = pd.read_excel(BytesIO(workbook_bytes))
    required = ["DrawNo", "DrawDate", "1stPrizeNo", "2ndPrizeNo", "3rdPrizeNo"]
    if any(column not in raw_df.columns for column in required):
        raise RuntimeError("Format TotoHistoryAll.xlsx dalam repo tidak sah.")

    validation_error = validate_update(
        raw_df, draw_no, draw_date, first, second, third
    )
    if validation_error:
        raise ValueError(validation_error)

    new_row = {
        "DrawNo": int(draw_no),
        "DrawDate": int(draw_date),
        "1stPrizeNo": int(first),
        "2ndPrizeNo": int(second),
        "3rdPrizeNo": int(third),
    }
    updated = pd.concat([raw_df, pd.DataFrame([new_row])], ignore_index=True)
    output = BytesIO()
    updated.to_excel(output, index=False, engine="openpyxl")

    response = requests.put(
        GITHUB_CONTENTS_API,
        headers=github_headers(token),
        json={
            "message": f"Update Toto Predictor Lite Draw {draw_no}",
            "content": base64.b64encode(output.getvalue()).decode("ascii"),
            "sha": current_sha,
            "branch": GITHUB_BRANCH,
        },
        timeout=30,
    )
    response.raise_for_status()


def copy_button(label, value, key):
    import json

    payload = json.dumps(str(value))
    components.html(
        f"""
        <style>
          html, body {{ margin:0 !important; padding:0 !important; width:100%; }}
          .copy-row {{ display:flex; justify-content:flex-start; align-items:center;
                       width:100%; margin:0 !important; padding:0 !important; }}
          .copy-btn {{ box-sizing:border-box; display:inline-flex; align-items:center;
                       justify-content:center; height:44px; min-height:44px;
                       margin:0 !important; border:1.5px solid #64748b;
                       border-radius:10px; background:#ffffff; color:#243447;
                       padding:0 16px; font-family:'Source Sans Pro', sans-serif;
                       font-size:15px; font-weight:700; line-height:1.2;
                       letter-spacing:0; box-shadow:none; cursor:pointer; }}
          .copy-btn:hover {{ background:#f3f6fa; border-color:#334155; }}
          .copy-msg {{ margin-left:8px; color:#15803d; font-family:'Source Sans Pro', sans-serif;
                       font-size:14px; font-weight:600; }}
        </style>
        <div class="copy-row">
          <button class="copy-btn" onclick='navigator.clipboard.writeText({payload}).then(() => {{
              const msg = document.getElementById("msg_{key}");
              msg.innerText = "Disalin";
              setTimeout(() => msg.innerText = "", 1500);
          }})'>{label}</button>
          <span class="copy-msg" id="msg_{key}"></span>
        </div>
        """,
        height=58,
    )


def build_bridge_v1(first, second, third):
    numbers = [pad4(first), pad4(second), pad4(third)]
    existing = sorted(set("".join(numbers)))
    missing = sorted(set("0123456789") - set(existing))
    pair_rows = []
    base_pairs = []
    for source, number in zip(("1st", "2nd", "3rd"), numbers):
        for position, pair in zip(
            ("Front", "Middle", "Back"),
            (number[:2], number[1:3], number[2:4]),
        ):
            pair_rows.append(
                {"Source": source, "Pair Position": position, "Pair": pair}
            )
            base_pairs.append(pair)
    base_pairs = list(dict.fromkeys(base_pairs))

    rows = []
    seen = set()
    for pair in base_pairs:
        for missing_digit in missing:
            for existing_digit in existing:
                number = f"{pair}{missing_digit}{existing_digit}"
                family = family4(number)
                if family in seen:
                    continue
                seen.add(family)
                rows.append({"No": number, "Family": family, "Base Pair": pair})
    bridge_df = pd.DataFrame(rows, columns=["No", "Family", "Base Pair"])
    text = (
        "🧪 Toto Predictor - Bridge V1\n\n"
        f"Base Pairs:\n{' / '.join(base_pairs)}\n\n"
        f"Missing Digits:\n{' / '.join(missing)}\n\n"
        f"Existing Digits:\n{' / '.join(existing)}\n\n"
        f"Bridge Numbers (Total: {len(bridge_df)}):\n"
    )
    values = bridge_df["No"].tolist()
    text += "\n".join(
        " / ".join(values[index:index + 10])
        for index in range(0, len(values), 10)
    ) or "Tiada output."
    return pd.DataFrame(pair_rows), bridge_df, text


def build_bridge_v2(first, second, third):
    """Bridge V2: base pair + dua digit missing atau dua digit existing."""
    numbers = [pad4(first), pad4(second), pad4(third)]
    existing = sorted(set("".join(numbers)))
    missing = sorted(set("0123456789") - set(existing))
    pair_rows = []
    base_pairs = []
    for source, number in zip(("1st", "2nd", "3rd"), numbers):
        for position, pair in zip(
            ("Front", "Middle", "Back"),
            (number[:2], number[1:3], number[2:4]),
        ):
            pair_rows.append(
                {"Source": source, "Pair Position": position, "Pair": pair}
            )
            base_pairs.append(pair)
    base_pairs = list(dict.fromkeys(base_pairs))

    records = {}
    for pair in base_pairs:
        for pool, mode in ((missing, "2 Missing"), (existing, "2 Existing")):
            for digit_1 in pool:
                for digit_2 in pool:
                    if digit_1 == digit_2:
                        continue
                    number = f"{pair}{digit_1}{digit_2}"
                    record = records.setdefault(
                        number,
                        {"No": number, "Mode": set(), "Base Pair": set()},
                    )
                    record["Mode"].add(mode)
                    record["Base Pair"].add(pair)

    rows = [
        {
            "No": record["No"],
            "Mode": " / ".join(sorted(record["Mode"])),
            "Base Pair": " / ".join(sorted(record["Base Pair"])),
        }
        for record in records.values()
    ]
    bridge_df = pd.DataFrame(rows, columns=["No", "Mode", "Base Pair"])
    text = (
        "🧪 Toto Predictor - Bridge V2\n\n"
        f"Base Pairs:\n{' / '.join(base_pairs)}\n\n"
        f"Missing Digits:\n{' / '.join(missing)}\n\n"
        f"Existing Digits:\n{' / '.join(existing)}"
    )
    for mode in ("2 Missing", "2 Existing"):
        values = (
            bridge_df.loc[
                bridge_df["Mode"].str.contains(mode, regex=False), "No"
            ].tolist()
            if not bridge_df.empty
            else []
        )
        text += f"\n\n{mode} Numbers (Total: {len(values)}):\n"
        text += "\n".join(
            " / ".join(values[index:index + 10])
            for index in range(0, len(values), 10)
        ) or "Tiada output."
    return pd.DataFrame(pair_rows), bridge_df, text


@st.cache_data(show_spinner=False)
def run_lite_backtest(history, draw_count):
    """Uji Bridge V1 dan V2 sahaja pada peralihan draw sejarah."""
    test_history = history.tail(min(int(draw_count), len(history))).reset_index(drop=True)
    quick_rows = []
    detail_rows = []

    for index, source in test_history.iterrows():
        first = pad4(source["first"])
        second = pad4(source["second"])
        third = pad4(source["third"])
        pair_v1, bridge_v1, _ = build_bridge_v1(first, second, third)
        pair_v2, bridge_v2, _ = build_bridge_v2(first, second, third)

        has_next = index + 1 < len(test_history)
        next_row = test_history.iloc[index + 1] if has_next else None
        next_numbers = (
            [pad4(next_row[column]) for column in ("first", "second", "third")]
            if has_next
            else []
        )
        v1_families = set(bridge_v1["Family"].astype(str))
        v2_families = set(bridge_v2["No"].map(family4))
        v1_hits = [number for number in next_numbers if family4(number) in v1_families]
        v2_hits = [number for number in next_numbers if family4(number) in v2_families]

        source_result = " / ".join((first, second, third))
        next_result = " / ".join(next_numbers) if has_next else "Belum ada next draw"
        quick_rows.append(
            {
                "Source Draw": str(source["draw_no"]),
                "Source Result": source_result,
                "Next Draw": str(next_row["draw_no"]) if has_next else "Belum ada next draw",
                "Next Result": next_result,
                "Bridge V1 Hit No": " / ".join(v1_hits),
                "Bridge V2 Hit No": " / ".join(v2_hits),
            }
        )

        base_pairs = list(dict.fromkeys(pair_v1["Pair"].astype(str).tolist()))
        existing = sorted(set(first + second + third))
        missing = sorted(set("0123456789") - set(existing))
        detail_rows.append(
            {
                "Source Draw": str(source["draw_no"]),
                "Source Date": str(source["draw_date"]),
                "Source 1st": first,
                "Source 2nd": second,
                "Source 3rd": third,
                "Base Pairs": " / ".join(base_pairs),
                "Missing Digits": " / ".join(missing),
                "Existing Digits": " / ".join(existing),
                "Bridge V1 Count": len(bridge_v1),
                "Bridge V1 Numbers": " / ".join(bridge_v1["No"].astype(str)),
                "Bridge V2 Count": len(bridge_v2),
                "Bridge V2 Numbers": " / ".join(bridge_v2["No"].astype(str)),
                "Next Draw": str(next_row["draw_no"]) if has_next else "",
                "Next Result": " / ".join(next_numbers),
                "Bridge V1 Hit": "YES" if v1_hits else "NO",
                "Bridge V1 Hit No": " / ".join(v1_hits),
                "Bridge V2 Hit": "YES" if v2_hits else "NO",
                "Bridge V2 Hit No": " / ".join(v2_hits),
            }
        )

    quick_df = pd.DataFrame(quick_rows)
    detail_df = pd.DataFrame(detail_rows)
    completed = max(len(quick_df) - 1, 0)
    v1_hit_count = int(quick_df.iloc[:completed]["Bridge V1 Hit No"].ne("").sum())
    v2_hit_count = int(quick_df.iloc[:completed]["Bridge V2 Hit No"].ne("").sum())
    unique_hit_count = int(
        (
            quick_df.iloc[:completed]["Bridge V1 Hit No"].ne("")
            | quick_df.iloc[:completed]["Bridge V2 Hit No"].ne("")
        ).sum()
    )
    rate = lambda value: round((value / completed * 100), 1) if completed else 0.0
    summary_df = pd.DataFrame(
        {
            "Metric": [
                "Jumlah Draw", "Draw Selesai", "Draw Pending",
                "Bridge V1 Hit", "Bridge V1 Hit Rate %",
                "Bridge V2 Hit", "Bridge V2 Hit Rate %",
                "Bridge V1 atau V2 Hit", "Total Unique Hit Rate %",
            ],
            "Value": [
                len(quick_df), completed, len(quick_df) - completed,
                v1_hit_count, rate(v1_hit_count), v2_hit_count,
                rate(v2_hit_count), unique_hit_count, rate(unique_hit_count),
            ],
        }
    )
    return quick_df, summary_df, detail_df


@st.cache_data(show_spinner=False)
def build_lite_backtest_excel(quick_df, summary_df, detail_df):
    """Bina fail Excel Lite dengan tiga tab sahaja."""
    from openpyxl.styles import Alignment, Font, PatternFill

    output = BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        quick_df.to_excel(writer, sheet_name="Quick Review", index=False)
        summary_df.to_excel(writer, sheet_name="Summary", index=False)
        detail_df.to_excel(writer, sheet_name="Detail", index=False)
        workbook = writer.book
        header_fill = PatternFill("solid", fgColor="17365D")
        header_font = Font(color="FFFFFF", bold=True)
        fills = {
            "v1": PatternFill("solid", fgColor="E2F0D9"),
            "v2": PatternFill("solid", fgColor="DDEBF7"),
        }

        for sheet in workbook.worksheets:
            sheet.freeze_panes = "A2"
            sheet.auto_filter.ref = sheet.dimensions
            sheet.sheet_view.showGridLines = False
            for cell in sheet[1]:
                cell.fill = header_fill
                cell.font = header_font
                cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
            sheet.row_dimensions[1].height = 32

        quick = workbook["Quick Review"]
        quick.sheet_properties.pageSetUpPr.fitToPage = True
        quick.page_setup.orientation = "landscape"
        quick.page_setup.fitToWidth = 1
        quick.column_dimensions["A"].width = 14
        quick.column_dimensions["B"].width = 24
        quick.column_dimensions["C"].width = 18
        quick.column_dimensions["D"].width = 24
        quick.column_dimensions["E"].width = 20
        quick.column_dimensions["F"].width = 20
        for row in range(2, quick.max_row + 1):
            quick.cell(row, 5).fill = fills["v1"]
            quick.cell(row, 6).fill = fills["v2"]
            for column in range(1, 7):
                quick.cell(row, column).alignment = Alignment(vertical="center", wrap_text=True)

        summary = workbook["Summary"]
        summary.column_dimensions["A"].width = 30
        summary.column_dimensions["B"].width = 18
        for row in range(2, summary.max_row + 1):
            summary.cell(row, 2).font = Font(bold=True)

        detail = workbook["Detail"]
        for column in detail.columns:
            letter = column[0].column_letter
            header = str(column[0].value)
            detail.column_dimensions[letter].width = 55 if "Numbers" in header else min(max(len(header) + 3, 13), 24)
        for row in range(2, detail.max_row + 1):
            for column in range(1, detail.max_column + 1):
                detail.cell(row, column).alignment = Alignment(vertical="top", wrap_text=True)
            detail.row_dimensions[row].height = 45

    output.seek(0)
    return output.getvalue()


def bridge_state(first, second, third):
    numbers = [pad4(first), pad4(second), pad4(third)]
    digit_counts = Counter("".join(numbers))
    unique_pairs = set()
    for number in numbers:
        unique_pairs.update((number[:2], number[1:3], number[2:4]))
    _, bridge_v1, _ = build_bridge_v1(*numbers)
    _, bridge_v2, _ = build_bridge_v2(*numbers)
    return {
        "missing": 10 - len(digit_counts),
        "max_repeat": max(digit_counts.values()),
        "repeat_digits": sum(value >= 2 for value in digit_counts.values()),
        "pairs": len(unique_pairs),
        "v1_count": len(bridge_v1),
        "v2_count": len(bridge_v2),
    }


@st.cache_data(show_spinner=False)
def choose_bridge_route(history, first, second, third, lookback=100):
    """Pilih tahap Bridge sahaja mengikut dasar Route Signal app utama."""
    current = bridge_state(first, second, third)
    samples = []
    start = max(0, len(history) - int(lookback) - 1)
    for index in range(start, len(history) - 1):
        source = history.iloc[index]
        target = history.iloc[index + 1]
        source_numbers = [pad4(source[column]) for column in ("first", "second", "third")]
        target_numbers = [pad4(target[column]) for column in ("first", "second", "third")]
        state = bridge_state(*source_numbers)
        _, v1_df, _ = build_bridge_v1(*source_numbers)
        _, v2_df, _ = build_bridge_v2(*source_numbers)
        target_families = {family4(number) for number in target_numbers}
        v1_hit = bool(set(v1_df["Family"].astype(str)) & target_families)
        v2_hit = bool(set(v2_df["No"].map(family4)) & target_families)
        distance = (
            abs(state["missing"] - current["missing"]) * 3
            + abs(state["max_repeat"] - current["max_repeat"]) * 2
            + abs(state["repeat_digits"] - current["repeat_digits"])
            + abs(state["pairs"] - current["pairs"])
            + abs(state["v1_count"] - current["v1_count"]) / 30
            + abs(state["v2_count"] - current["v2_count"]) / 60
        )
        samples.append(
            {
                "distance": float(distance),
                "recency": index,
                "v1_hit": v1_hit,
                "v2_hit": v2_hit,
            }
        )

    # App utama membandingkan lapan keadaan sejarah terdekat. Pada tahap Bridge,
    # V1 hanya dipilih apabila sokongannya mengatasi V2 dengan margin yang jelas;
    # selain itu pilihan kekal V2. Aras Match tidak dipaparkan dalam app Lite.
    nearest = sorted(samples, key=lambda row: (row["distance"], -row["recency"]))[:8]
    if not nearest:
        return {"route": "Bridge V2", "support": 0, "v1_rate": 0.0, "v2_rate": 0.0}
    weights = [1 / (1 + row["distance"]) for row in nearest]
    total_weight = sum(weights)
    v1_rate = sum(weight * row["v1_hit"] for weight, row in zip(weights, nearest)) / total_weight
    v2_rate = sum(weight * row["v2_hit"] for weight, row in zip(weights, nearest)) / total_weight
    route = "Bridge V1" if v1_rate > v2_rate + 0.25 else "Bridge V2"
    return {
        "route": route,
        "support": len(nearest),
        "v1_rate": round(v1_rate * 100, 1),
        "v2_rate": round(v2_rate * 100, 1),
    }


@st.cache_data(show_spinner=False)
def build_pair_priority(history, first, second, third):
    slots = [
        ("1st", "Front", 0, "first"),
        ("1st", "Middle", 1, "first"),
        ("1st", "Back", 2, "first"),
        ("2nd", "Front", 0, "second"),
        ("2nd", "Middle", 1, "second"),
        ("2nd", "Back", 2, "second"),
        ("3rd", "Front", 0, "third"),
        ("3rd", "Middle", 1, "third"),
        ("3rd", "Back", 2, "third"),
    ]
    v1_hits = Counter()
    transitions = len(history) - 1
    for index in range(transitions):
        source_numbers = [
            pad4(history.iloc[index][column])
            for column in ("first", "second", "third")
        ]
        existing = sorted(set("".join(source_numbers)))
        missing = sorted(set("0123456789") - set(existing))
        targets = {
            family4(history.iloc[index + 1][column])
            for column in ("first", "second", "third")
        }
        for source, position, start, column in slots:
            pair = pad4(history.iloc[index][column])[start:start + 2]
            v1_families = {
                family4(f"{pair}{missing_digit}{existing_digit}")
                for missing_digit in missing
                for existing_digit in existing
            }
            if v1_families & targets:
                v1_hits[(source, position)] += 1

    current = {"first": pad4(first), "second": pad4(second), "third": pad4(third)}
    rows = []
    for order, (source, position, start, column) in enumerate(slots):
        v1 = int(v1_hits[(source, position)])
        rows.append(
            {
                "Source": source,
                "Pair Position": position,
                "Current Pair": current[column][start:start + 2],
                "Historical Hit": v1,
                "Transitions": transitions,
                "_Order": order,
            }
        )
    ranked = pd.DataFrame(rows).sort_values(
        ["Historical Hit", "_Order"], ascending=[False, True], kind="stable"
    ).reset_index(drop=True)
    ranked.insert(0, "Priority", range(1, len(ranked) + 1))
    return ranked.drop(columns="_Order")


def build_pair_numbers(pair, audit_row, first, second, third):
    current = [pad4(first), pad4(second), pad4(third)]
    existing = sorted(set("".join(current)))
    missing = sorted(set("0123456789") - set(existing))
    pair = str(pair).zfill(2)[-2:]
    records = {}

    def add(number, route):
        family = family4(number)
        records.setdefault(
            (route, family),
            {"Pair": pair, "No": number, "Family": family, "Route": route},
        )

    for missing_digit in missing:
        for existing_digit in existing:
            add(f"{pair}{missing_digit}{existing_digit}", "Bridge V1")
    frame = pd.DataFrame(
        records.values(), columns=["Pair", "No", "Family", "Route"]
    )
    lines = [
        "🧭 Toto Predictor - Pilihan Mengikut Pair",
        "",
        f"Pair Pilihan: {pair}",
    ]
    values = frame["No"].tolist()
    lines.extend(["", f"Bridge V1 (Pilihan Unik: {len(values)}):"])
    lines.extend(
        " / ".join(values[index:index + 10])
        for index in range(0, len(values), 10)
    )
    return frame, "\n".join(lines)


def build_pair_numbers_v2(pair, first, second, third):
    current = [pad4(first), pad4(second), pad4(third)]
    existing = sorted(set("".join(current)))
    missing = sorted(set("0123456789") - set(existing))
    pair = str(pair).zfill(2)[-2:]
    records = {}
    for pool, mode in ((missing, "2 Missing"), (existing, "2 Existing")):
        for digit_1 in pool:
            for digit_2 in pool:
                if digit_1 == digit_2:
                    continue
                number = f"{pair}{digit_1}{digit_2}"
                record = records.setdefault(
                    number, {"Pair": pair, "No": number, "Mode": set()}
                )
                record["Mode"].add(mode)
    rows = [
        {
            "Pair": record["Pair"],
            "No": record["No"],
            "Mode": " / ".join(sorted(record["Mode"])),
        }
        for record in records.values()
    ]
    frame = pd.DataFrame(rows, columns=["Pair", "No", "Mode"])
    values = frame["No"].tolist()
    lines = [
        "🧭 Toto Predictor - Pilihan Pair Bridge V2",
        "",
        f"Pair Pilihan: {pair}",
        "",
        f"Bridge V2 (Pilihan Unik: {len(values)}):",
    ]
    lines.extend(
        " / ".join(values[index:index + 10])
        for index in range(0, len(values), 10)
    )
    return frame, "\n".join(lines)


def render_pair_selection(priority_df, first, second, third):
    """Paparan nombor Bridge V1/V2 sebagai cip mendatar seperti Rumah A."""
    st.subheader("🧭 Pilihan Pair Bridge V1 & V2")

    pairs = list(dict.fromkeys(
        str(value).zfill(2)[-2:]
        for value in priority_df["Current Pair"].tolist()
    ))
    if not pairs:
        st.info("Tiada pair untuk dipaparkan.")
        return

    selected_pair = st.selectbox(
        "Pilih Pair",
        options=pairs,
        format_func=lambda pair: f"PAIR {pair}",
        key="unified_pair_selection",
    )
    same_pair = priority_df[
        priority_df["Current Pair"].astype(str).str.zfill(2).str[-2:]
        == selected_pair
    ]
    v1_row = same_pair.iloc[0]
    v1_df, v1_copy = build_pair_numbers(
        selected_pair, v1_row, first, second, third
    )
    v2_df, v2_copy = build_pair_numbers_v2(
        selected_pair, first, second, third
    )

    v1_tab, v2_tab = st.tabs([
        f"Bridge V1 ({len(v1_df)})",
        f"Bridge V2 ({len(v2_df)})",
    ])

    def show_number_chips(frame, copy_text, copy_key):
        numbers = frame["No"].astype(str).tolist()
        chips = []
        for index, number in enumerate(numbers):
            # Semua nombor menggunakan gaya cerah yang konsisten dan jelas.
            style = "background:#f3f6fa;color:#172b4d;border:1px solid #667085;"
            chips.append(
                f'<span style="display:inline-flex;align-items:center;justify-content:center;'
                f'min-width:78px;height:44px;padding:0 13px;box-sizing:border-box;'
                f'border-radius:13px;font-size:17px;font-weight:800;letter-spacing:1px;'
                f'white-space:nowrap;{style}">{number}</span>'
            )
        html = (
            '<div style="display:flex;flex-wrap:wrap;align-items:center;gap:9px;'
            'width:100%;padding:5px 0 13px;">'
            + "".join(chips)
            + "</div>"
        )
        st.markdown(html, unsafe_allow_html=True)
        copy_button("Copy", copy_text, copy_key)

    with v1_tab:
        show_number_chips(v1_df, v1_copy, f"unified_pair_v1_{selected_pair}")
    with v2_tab:
        show_number_chips(v2_df, v2_copy, f"unified_pair_v2_{selected_pair}")


def build_chart_3d(first, second, third, bridge_v1_df, bridge_v2_df):
    numbers = [pad4(first), pad4(second), pad4(third)]
    digit_sums = [sum(int(digit) for digit in number) for number in numbers]
    digit_roots = [0 if value == 0 else 1 + (value - 1) % 9 for value in digit_sums]
    total_sum = str(sum(digit_sums))
    root_sum = str(sum(digit_roots))
    cross_rows = [
        "".join(str(int(top) + int(bottom)) for bottom in root_sum)
        for top in total_sum
    ]
    final_row = str(sum(int(digit) for digit in total_sum)) + str(
        sum(int(digit) for digit in root_sum)
    )
    derived_rows = cross_rows + [final_row]
    chart_rows = [total_sum, root_sum] + derived_rows

    choices = []
    seen = set()
    max_width = max(len(row) for row in derived_rows)
    for column in range(max_width):
        if all(column < len(row) for row in derived_rows):
            value = "".join(row[column] for row in derived_rows)
            if len(value) == 3 and ("Menegak", value) not in seen:
                seen.add(("Menegak", value))
                choices.append({"Pilihan": "Menegak", "3D": value})
    for row_index in range(len(derived_rows) - 1):
        top_row = derived_rows[row_index]
        bottom_row = derived_rows[row_index + 1]
        for column in range(min(len(top_row), len(bottom_row)) - 1):
            variants = [
                ("L Kiri", top_row[column] + bottom_row[column] + bottom_row[column + 1]),
                ("L Kanan", top_row[column + 1] + bottom_row[column + 1] + bottom_row[column]),
            ]
            if row_index < len(cross_rows) - 1:
                variants.append(
                    ("L Atas", top_row[column] + bottom_row[column] + top_row[column + 1])
                )
            for label, value in variants:
                if label != "Menegak" and any(
                    old_label != "Menegak" and old_value == value
                    for old_label, old_value in seen
                ):
                    continue
                if (label, value) not in seen:
                    seen.add((label, value))
                    choices.append({"Pilihan": label, "3D": value})
    choices_df = pd.DataFrame(choices, columns=["Pilihan", "3D"])

    confirmed = []
    for _, choice in choices_df.iterrows():
        anchor = str(choice["3D"])
        for bridge, frame in (("V1", bridge_v1_df), ("V2", bridge_v2_df)):
            for number in frame.get("No", pd.Series(dtype=str)).astype(str):
                if not (Counter(anchor) - Counter(pad4(number))):
                    confirmed.append(
                        {
                            "Pilihan": choice["Pilihan"],
                            "3D": anchor,
                            "No": pad4(number),
                            "Bridge": bridge,
                        }
                    )
    confirmed_df = pd.DataFrame(
        confirmed, columns=["Pilihan", "3D", "No", "Bridge"]
    ).drop_duplicates()
    vertical = choices_df.loc[choices_df["Pilihan"] == "Menegak", "3D"].tolist()
    l_choices = choices_df.loc[choices_df["Pilihan"] != "Menegak", "3D"].tolist()
    text = (
        "🧩 Toto Predictor - Carta 3D\n\n"
        f"Top 3: {' / '.join(numbers)}\n"
        f"Jumlah Digit: {' / '.join(str(value) for value in digit_sums)}\n"
        f"Digital Root: {' / '.join(str(value) for value in digit_roots)}\n"
        f"Asas: {total_sum} / {root_sum}\n\n"
        + "\n".join(chart_rows)
        + f"\n\nPilihan Menegak: {' / '.join(vertical) or 'Tiada'}"
        + f"\nPilihan L: {' / '.join(l_choices) or 'Tiada'}"
    )
    return text, chart_rows, vertical, l_choices, confirmed_df


try:
    history, data_source = load_history()
except Exception as error:
    st.error(str(error))
    st.stop()

latest = history.iloc[-1]
draw_no_display = str(latest["draw_no"])
first_display = pad4(latest["first"])
second_display = pad4(latest["second"])
third_display = pad4(latest["third"])
date_display = str(latest["draw_date"])

st.markdown(
    f"""
    <section class="latest-result-card">
      <div class="latest-result-heading">
        <strong>📅 KEPUTUSAN TERKINI</strong>
        <div class="latest-result-meta">
          <span class="latest-result-drawno">Draw No: {draw_no_display}</span>
          <span class="latest-result-date">Tarikh: {date_display}</span>
        </div>
      </div>
      <div class="latest-result-grid">
        <div class="latest-result-item is-first">
          <span class="latest-result-label">1st Prize</span>
          <span class="latest-result-number">{first_display}</span>
        </div>
        <div class="latest-result-item is-second">
          <span class="latest-result-label">2nd Prize</span>
          <span class="latest-result-number">{second_display}</span>
        </div>
        <div class="latest-result-item is-third">
          <span class="latest-result-label">3rd Prize</span>
          <span class="latest-result-number">{third_display}</span>
        </div>
      </div>
    </section>
    """,
    unsafe_allow_html=True,
)

with st.expander("📝 Update Keputusan", expanded=False):
    update_columns = st.columns(2)
    new_draw_no = update_columns[0].text_input(
        "Draw No baharu", key="lite_new_draw_no"
    ).strip()
    new_draw_date = update_columns[1].text_input(
        "Tarikh baharu (YYYYMMDD)", key="lite_new_draw_date", max_chars=8
    ).strip()
    prize_columns = st.columns(3)
    new_first = prize_columns[0].text_input(
        "1st Prize baharu", key="lite_new_first", max_chars=4
    ).strip()
    new_second = prize_columns[1].text_input(
        "2nd Prize baharu", key="lite_new_second", max_chars=4
    ).strip()
    new_third = prize_columns[2].text_input(
        "3rd Prize baharu", key="lite_new_third", max_chars=4
    ).strip()
    confirm_update = st.checkbox(
        "Saya telah menyemak dan mengesahkan keputusan ini.",
        key="lite_confirm_update",
    )

    if st.button("Simpan Keputusan", key="lite_save_result"):
        if not confirm_update:
            st.error("Tandakan kotak pengesahan sebelum menyimpan.")
        else:
            try:
                with st.spinner("Menyimpan keputusan ke repo Lite..."):
                    update_github_history(
                        new_draw_no,
                        new_draw_date,
                        new_first,
                        new_second,
                        new_third,
                    )
                load_history.clear()
                st.success(f"Draw {new_draw_no} berjaya disimpan.")
                st.rerun()
            except ValueError as error:
                st.error(str(error))
            except requests.HTTPError as error:
                status = getattr(error.response, "status_code", "")
                st.error(
                    f"GitHub menolak kemas kini ({status}). "
                    "Semak token dan akses repo Lite."
                )
            except Exception as error:
                st.error(f"Kemas kini gagal: {error}")

with st.expander("🧪 Backtest Bridge V1 + V2", expanded=False):
    draw_options = [value for value in (30, 50, 100, 200, 500) if value <= len(history)]
    if len(history) not in draw_options and len(history) < 30:
        draw_options.append(len(history))
    default_index = draw_options.index(100) if 100 in draw_options else len(draw_options) - 1
    backtest_draws = st.selectbox(
        "Jumlah source draw untuk test",
        draw_options,
        index=default_index,
        key="lite_backtest_draws",
    )
    if st.button("Run Backtest", key="run_lite_backtest"):
        with st.spinner("Backtest sedang berjalan..."):
            quick_review, summary, detail = run_lite_backtest(
                history, backtest_draws
            )
            workbook_bytes = build_lite_backtest_excel(
                quick_review, summary, detail
            )
            st.session_state["lite_backtest_result"] = {
                "draws": backtest_draws,
                "quick": quick_review,
                "summary": summary,
                "detail": detail,
                "excel": workbook_bytes,
            }

    backtest_result = st.session_state.get("lite_backtest_result")
    if backtest_result:
        completed = int(
            backtest_result["summary"].loc[
                backtest_result["summary"]["Metric"] == "Draw Selesai", "Value"
            ].iloc[0]
        )
        st.success(f"Backtest selesai: {completed} draw lengkap diuji.")
        with st.container(key="lite_backtest_panels"):
            with st.expander("Lihat Summary", expanded=False):
                render_backtest_table(backtest_result["summary"])
            with st.expander("Lihat Quick Review", expanded=False):
                render_backtest_table(backtest_result["quick"])
            with st.expander("Lihat Detail", expanded=False):
                render_backtest_table(backtest_result["detail"])
        st.download_button(
            "Download Backtest Excel",
            data=backtest_result["excel"],
            file_name=(
                f"Toto_Predictor_Lite_Backtest_"
                f"{backtest_result['draws']}_Draw.xlsx"
            ),
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            key="download_lite_backtest",
        )

st.subheader("🎲 Jana Analisis")
input_columns = st.columns(3)
first = input_columns[0].text_input("1st Prize", value=pad4(latest["first"]), max_chars=4)
second = input_columns[1].text_input("2nd Prize", value=pad4(latest["second"]), max_chars=4)
third = input_columns[2].text_input("3rd Prize", value=pad4(latest["third"]), max_chars=4)

if st.button("Generate", type="primary"):
    if not all(value.isdigit() and len(value) == 4 for value in (first, second, third)):
        st.error("Masukkan tepat empat digit untuk setiap keputusan.")
    else:
        st.session_state["generated_values"] = (first, second, third)

if "generated_values" not in st.session_state:
    st.stop()

first, second, third = st.session_state["generated_values"]
priority_df = build_pair_priority(history, first, second, third)
pair_df, bridge_df, bridge_text = build_bridge_v1(first, second, third)
bridge_v2_pair_df, bridge_v2_df, bridge_v2_text = build_bridge_v2(
    first, second, third
)

# Top 10 Route dan Top pilihan 3D menggunakan enjin ranking Rumah A Predictor.
# Tetapan sama seperti paparan lalai Rumah A: Top 10, singkirkan draw terkini.
_route_history = history.reset_index(drop=True)
_route_last = _route_history.iloc[-1]
_route_first = pad4(first)
_route_second = pad4(second)
_route_third = pad4(third)

_route_bridge_v1 = build_bridge_v1(_route_first, _route_second, _route_third)[1]
_route_bridge_v2 = build_bridge_v2(_route_first, _route_second, _route_third)[1]
_route_frames = {
    "1st V1": build_1st_missing_digit_engine(_route_history, _route_first, _route_second, _route_third, _route_bridge_v1, _route_bridge_v2, lookback=100),
    "1st V2": build_1st_second_third_pair_engine(_route_history, _route_first, _route_second, _route_third, lookback=100),
    "2nd V1": build_2d_missing_first_digit_engine(_route_history, _route_first, _route_second, _route_third, _route_bridge_v1, _route_bridge_v2, lookback=100),
    "2nd V2": build_2d_first_third_pair_engine(_route_history, _route_first, _route_second, _route_third, lookback=100),
    "3rd V1": build_3rd_missing_first_digit_engine(_route_history, _route_first, _route_second, _route_third, _route_bridge_v1, _route_bridge_v2, lookback=100),
    "3rd V2": build_3rd_first_second_pair_engine(_route_history, _route_first, _route_second, _route_third, lookback=100),
}
_route_signals = {
    "1st": build_1st_route_signal(_route_history, _route_first, _route_second, _route_third, lookback=100),
    "2nd": build_2d_route_signal(_route_history, _route_first, _route_second, _route_third, lookback=100),
    "3rd": build_3rd_route_signal(_route_history, _route_first, _route_second, _route_third, lookback=100),
}
_route_wanted = (
    ("1st V1", "1st", "1st 2D + Missing"), ("1st V2", "1st", "1st 2D + 2nd & 3rd"),
    ("2nd V1", "2nd", "2D + Missing"), ("2nd V2", "2nd", "2D + 1st & 3rd"),
    ("3rd V1", "3rd", "3rd 2D + Missing"), ("3rd V2", "3rd", "3rd 2D + 1st & 2nd"),
)
_selected_route_frames = {
    name: _route_frames[name].get("all", pd.DataFrame())
    for name, prize, signal_name in _route_wanted
    if _route_signals[prize]["signal"] == signal_name
}
_route_support = {name: _route_signals[prize].get("support", 0) for name, prize, _ in _route_wanted}
_route_skip_keys = recent_family_keys(_route_history, 1)
_route_seed = int(float(_route_last["draw_no"]))
_route_ranked = rank_candidates_consensus(
    _selected_route_frames, _route_support, top_n=10,
    exclude_keys=_route_skip_keys, seed=_route_seed,
)


def _render_lite_number_list(title, values, key):
    st.markdown(f"**{title}**")
    values = [str(value).zfill(4)[-4:] for value in values]
    if not values:
        st.caption("Tiada nombor untuk dipaparkan.")
        return
    chips = []
    for index, value in enumerate(values):
        # Semua nombor menggunakan latar cerah supaya tulisan jelas pada telefon.
        bg = "#f4f6f8"
        fg = "#172b4d"
        border = "#98a2b3"
        chips.append(
            f'<span style="display:inline-flex;align-items:center;justify-content:center;'
            f'min-width:78px;height:44px;padding:0 13px;box-sizing:border-box;'
            f'border-radius:13px;font-size:17px;font-weight:800;letter-spacing:1px;'
            f'white-space:nowrap;background:{bg};color:{fg};border:1px solid {border};">{value}</span>'
        )
    st.markdown(
        '<div style="display:flex;flex-wrap:wrap;align-items:center;gap:9px;width:100%;padding:5px 0 10px;">'
        + "".join(chips) + "</div>", unsafe_allow_html=True,
    )
    copy_button("Copy", "  ".join(values), key)


_render_lite_number_list(
    "Top 10 nombor route terpilih",
    _route_ranked["Calon"].astype(str).tolist() if not _route_ranked.empty else [],
    "route_top10_lite",
)

_d3_net_lite = three_digit_net([_route_first, _route_second, _route_third])
_d3_ranked_lite = rank_three_digit(
    _d3_net_lite,
    exclude_keys=set(_route_skip_keys) | set(_route_ranked["Keluarga"].astype(str).tolist()),
    top_n=10, seed=_route_seed,
)
_render_lite_number_list(
    "Top pilihan 3D draw terakhir",
    _d3_ranked_lite["Calon"].astype(str).tolist() if _d3_ranked_lite is not None and not _d3_ranked_lite.empty else [],
    "d3_top10_lite",
)

# Paparan analisis Bridge V1/V2 terperinci dan Visualisasi Carta 3D
# tidak dipaparkan untuk memastikan antaramuka lebih ringkas.
# Pengiraan dan pemilihan Pair Bridge dikekalkan.
render_pair_selection(priority_df, first, second, third)



