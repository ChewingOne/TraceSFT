"""Shared report and evidence components for the Streamlit workbench."""

import csv
import io
import json

import pandas as pd
import streamlit as st

from thesis_system.workbench.design import render_evidence_quote, status_chip


def download_json(label, value, filename):
    st.download_button(label, json.dumps(value, ensure_ascii=False, indent=2), filename, "application/json")


def download_csv(label, rows, filename):
    if not rows:
        return
    content = io.StringIO(newline="")
    writer = csv.DictWriter(content, fieldnames=list(rows[0]))
    writer.writeheader()
    for row in rows:
        writer.writerow({
            key: "'" + value if isinstance(value, str) and value.lstrip()[:1] in {"=", "+", "-", "@"} else value
            for key, value in row.items()
        })
    st.download_button(label, content.getvalue().encode("utf-8-sig"), filename, "text/csv")


def _tsv_dataframe(rows):
    if not rows:
        return pd.DataFrame()
    width = max(len(row) for row in rows)
    padded = [list(row) + [""] * (width - len(row)) for row in rows]
    if len(padded) >= 2 and any(cell.strip() for cell in padded[0]):
        seen = {}
        columns = []
        for idx, raw in enumerate(padded[0], start=1):
            base = raw.strip() or f"列 {idx}"
            count = seen.get(base, 0) + 1
            seen[base] = count
            columns.append(base if count == 1 else f"{base} ({count})")
        return pd.DataFrame(padded[1:], columns=columns)
    return pd.DataFrame(padded, columns=[f"列 {idx}" for idx in range(1, width + 1)])


def evidence_cards(sources):
    for source in sources:
        label = source["evidence_id"]
        text = source.get("quote", source.get("text", ""))
        if text.startswith("Table (TSV)\n"):
            rows = list(csv.reader(io.StringIO(text.partition("\n")[2]), delimiter="\t"))
            with st.expander(f"表格资料 · {label}", expanded=True):
                st.dataframe(_tsv_dataframe(rows), hide_index=True, width="stretch")
        else:
            render_evidence_quote(label, text)


def status_badge(label, tone="neutral"):
    tones = {"positive": "good", "negative": "bad", "warning": "waiting", "active": "active", "neutral": "neutral"}
    st.html(status_chip(label, tones.get(tone, "neutral")))
