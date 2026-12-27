#!/usr/bin/env python3
"""Deterministic 10,000-page Hebrew-first technical corpus generator for Aristo E2E benchmark.

Generates 100 Markdown documents under `bench-data/corpus-10k/` (~10,000 pages, ~22-24 MB)
spanning 8 diverse technical/operational domains, stratified 60 `dev` / 40 `holdout`,
plus a full structured manifest at `bench-data/corpus-10k-manifest.json`.

Usage:
    python3 scripts/bench/generate-10k-corpus.py
    python3 scripts/bench/generate-10k-corpus.py --verify
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from pathlib import Path
from typing import Any

SEED = 20261226
DEFAULT_OUT_DIR = Path("bench-data/corpus-10k")
DEFAULT_MANIFEST = Path("bench-data/corpus-10k-manifest.json")

# Globally absent topics/technologies guaranteed NEVER to appear anywhere in the corpus (for Tier 6 abstention checks).
GLOBALLY_ABSENT_TOPICS = [
    "הנעה גרעינית איזוטופית RTG לכלי טיס",
    "מכלי מימן נוזלי קריאוגני LH2 בכנפיים",
    "מבער אחורי על-קולי במסוקי תובלה",
    "שיגור כטב\"ם מצינור טורפדו של צוללת שקועה",
    "רשת אלחוטית Wi-Fi 7 לאורחים בתוך מתחם מבודד Air-Gap",
    "מצבר ליתיום-גופרית Li-S להנעת רוטור ראשי",
    "מערכת קירור נתרן נוזלי למכ\"ם מוטס",
    "מגלשי נחיתה לקרחונים ארקטיים במסוק להטוט-7",
    "קוד תקלה DECU 165% במנוע טורבו-ציר",
    "תדלוק אווירי מבום קשיח KC-46 למסוק עטלף-ים",
]

DOMAINS: dict[str, dict[str, str]] = {
    "aviation_platforms": {
        "name_he": "פלטפורמות תעופתיות, נתונים ומגבלות ונהלי חירום",
        "branch": "חיל האוויר — להק אוויר ומחלקת ספרות טיסה",
    },
    "avionics_radar_comm": {
        "name_he": "אוויוניקה, מכ\"ם, לוחמה אלקטרונית ותקשורת מוצפנת",
        "branch": "להק הציוד — ענף אוויוניקה, מכ\"ם ומערכות תקשוב מוטסות",
    },
    "mechanical_hydraulic_maint": {
        "name_he": "אחזקה מכאנית, הידראוליקה, מנועים ובדיקות אל-הרס",
        "branch": "להק הציוד — מחלקת הנדסת מערכות מכאניות והנעה",
    },
    "ground_safety_hazmat_fire": {
        "name_he": "בטיחות קרקע, חומרים מסוכנים ומערכות כיבוי אש",
        "branch": "מפקדת בטיחות וביקורת איכות — ענף חומ\"ס וכבאות תעופתית",
    },
    "aviation_medicine_sar": {
        "name_he": "רפואת תעופה, פיזיולוגיית גובה וחילוץ קרבי מוטס",
        "branch": "ירפ\"א ויחידת החילוץ והפינוי בהיטס — ענף רפואה מבצעית",
    },
    "logistics_supply_munitions": {
        "name_he": "לוגיסטיקה, שרשרת אספקה, חיי מדף ואחסון חימוש",
        "branch": "אגף הלוגיסטיקה האווירית — ענף אחסנה, חימוש ושינוע אווירי",
    },
    "it_cyber_airgap": {
        "name_he": "מחשוב מבצעי, רשתות מבודדות, הלבנה והגנת סייבר",
        "branch": "יחידת אופק והגנת סייבר — ענף הלבנה, הצפנה ורשתות מבודדות",
    },
    "training_flighttest_governance": {
        "name_he": "הדרכה, ניסויי טיסה, כשירות צוותים וממשל מבצעי",
        "branch": "מרכז ניסויי טיסה (מנ\"ט) ומחלקת תורת הדרכה וכשירות אווירית",
    },
}

# 12 distinct sibling aviation platforms with overlapping metric labels and zero value collisions.
AVIATION_PLATFORMS: dict[str, dict[str, Any]] = {
    "yanshuf_m": {
        "name_he": "ינשוף-מ'",
        "code": "UH-60M",
        "category_he": "מסוק סער ותובלה בינוני מתקדם",
        "engine_model": "2 × GE T700-GE-701D",
        "crew_min": "2 טייסים + מכונאי מוטס",
        "length_m": "19.84 m",
        "fuselage_m": "15.51 m",
        "width_m": "7.42 m",
        "height_m": "5.38 m",
        "rotor_or_span_label": "קוטר רוטור ראשי",
        "rotor_or_span_m": "16.41 m",
        "mtow_lb": "23,500 lb",
        "vne_kt": "195K",
        "oei_speed_kt": "134K",
        "nr_cont": "96-101%",
        "nr_trans": "101-108%",
        "tgt_takeoff_12s": "954°C",
        "tgt_30min": "862°C",
        "tgt_cont": "816°C",
        "ng_cont": "0-99.4%",
        "ng_12s": "105.6%",
        "hyd_main_psi": "3,050 PSI",
        "apu_accum_min_psi": "2,850 PSI",
        "rotor_brake_park_psi": "480-620 PSI",
        "rotor_brake_stop_psi": "165-190 PSI",
        "min_fuel_lb": "380 lb",
        "fuel_press_refuel_psi": "54 PSI",
        "max_wind_start_kt": "47K",
        "cargo_hook_lb": "9,500 lb",
        "hoist_max_lb": "620 lb",
        "slope_ops_deg": "14°",
        "starter_cooldown_sec": "65 שנ'",
        "elec_batt_spec": "24 VDC / 44 Ah NiCd",
        "absent": ["מערכת תדלוק באוויר (AAR Probe)", "כנפוני דלתא על-קוליים", "מכ\"ם צוללות טבול בתדר נמוך"],
    },
    "yasur_2025": {
        "name_he": "יסעור-2025",
        "code": "CH-53K",
        "category_he": "מסוק תובלה כבד תלת-מנועי",
        "engine_model": "3 × GE T408-GE-400",
        "crew_min": "2 טייסים + 2 מכונאים מוטסים",
        "length_m": "30.18 m",
        "fuselage_m": "22.40 m",
        "width_m": "8.64 m",
        "height_m": "8.46 m",
        "rotor_or_span_label": "קוטר רוטור ראשי",
        "rotor_or_span_m": "24.08 m",
        "mtow_lb": "88,000 lb",
        "vne_kt": "172K",
        "oei_speed_kt": "142K",
        "nr_cont": "98-103%",
        "nr_trans": "103-109%",
        "tgt_takeoff_12s": "978°C",
        "tgt_30min": "894°C",
        "tgt_cont": "842°C",
        "ng_cont": "0-100.2%",
        "ng_12s": "106.8%",
        "hyd_main_psi": "3,150 PSI",
        "apu_accum_min_psi": "3,100 PSI",
        "rotor_brake_park_psi": "680-820 PSI",
        "rotor_brake_stop_psi": "240-275 PSI",
        "min_fuel_lb": "1,450 lb",
        "fuel_press_refuel_psi": "58 PSI",
        "max_wind_start_kt": "52K",
        "cargo_hook_lb": "36,000 lb",
        "hoist_max_lb": "660 lb",
        "slope_ops_deg": "11°",
        "starter_cooldown_sec": "90 שנ'",
        "elec_batt_spec": "28 VDC / 58 Ah LiFePO4",
        "absent": ["כיסא מפלט רקטי לצוות", "מגלשי סקי קבועים לשלג", "מצלמת פריסקופ תת-ימית"],
    },
    "saraf_d": {
        "name_he": "שרף-ד'",
        "code": "AH-64E",
        "category_he": "מסוק קרב ותקיפה דו-מנועי",
        "engine_model": "2 × GE T700-GE-701D/CC",
        "crew_min": "טייס אחורי + טייס קדמי/מקלען (CPG)",
        "length_m": "17.73 m",
        "fuselage_m": "15.06 m",
        "width_m": "5.23 m",
        "height_m": "4.95 m",
        "rotor_or_span_label": "קוטר רוטור ראשי",
        "rotor_or_span_m": "14.63 m",
        "mtow_lb": "23,000 lb",
        "vne_kt": "197K",
        "oei_speed_kt": "138K",
        "nr_cont": "97-102%",
        "nr_trans": "102-110%",
        "tgt_takeoff_12s": "961°C",
        "tgt_30min": "870°C",
        "tgt_cont": "822°C",
        "ng_cont": "0-99.1%",
        "ng_12s": "105.2%",
        "hyd_main_psi": "3,000 PSI",
        "apu_accum_min_psi": "2,920 PSI",
        "rotor_brake_park_psi": "510-640 PSI",
        "rotor_brake_stop_psi": "175-205 PSI",
        "min_fuel_lb": "310 lb",
        "fuel_press_refuel_psi": "50 PSI",
        "max_wind_start_kt": "45K",
        "cargo_hook_lb": "לא מותקן (ללא וו מטען חיצוני)",
        "hoist_max_lb": "לא מותקן (ללא מנוף חילוץ)",
        "slope_ops_deg": "12°",
        "starter_cooldown_sec": "60 שנ'",
        "elec_batt_spec": "24 VDC / 38 Ah AGM-Sealed",
        "absent": ["וו מתלה מטען חיצוני (CARGO HOOK)", "מנוף חילוץ חיצוני (RESCUE HOIST)", "תא נוסעים ל-14 לוחמים"],
    },
    "atalef_yam": {
        "name_he": "עטלף-ים",
        "code": "AS-565M3",
        "category_he": "מסוק סיור ימי ולוחמה נגד צוללות",
        "engine_model": "2 × Safran Arriel 2N",
        "crew_min": "2 טייסים + קצין סיור מוטס (קס\"ם)",
        "length_m": "13.68 m",
        "fuselage_m": "11.63 m",
        "width_m": "3.28 m",
        "height_m": "3.97 m",
        "rotor_or_span_label": "קוטר רוטור ראשי",
        "rotor_or_span_m": "11.94 m",
        "mtow_lb": "9,480 lb",
        "vne_kt": "165K",
        "oei_speed_kt": "118K",
        "nr_cont": "99-102.5%",
        "nr_trans": "102.5-106%",
        "tgt_takeoff_12s": "892°C",
        "tgt_30min": "838°C",
        "tgt_cont": "792°C",
        "ng_cont": "0-98.2%",
        "ng_12s": "103.4%",
        "hyd_main_psi": "2,540 PSI",
        "apu_accum_min_psi": "2,450 PSI",
        "rotor_brake_park_psi": "390-470 PSI",
        "rotor_brake_stop_psi": "140-162 PSI",
        "min_fuel_lb": "225 lb",
        "fuel_press_refuel_psi": "44 PSI",
        "max_wind_start_kt": "50K",
        "cargo_hook_lb": "3,520 lb",
        "hoist_max_lb": "600 lb",
        "slope_ops_deg": "10°",
        "starter_cooldown_sec": "45 שנ'",
        "elec_batt_spec": "24 VDC / 32 Ah NiCd-Marine",
        "absent": ["מוט תדלוק באוויר (AAR)", "תותח גחון 30 מ\"מ מיוצב", "מערכת דיחוס תא לגובה 40,000 רגל"],
    },
    "lahatut_7": {
        "name_he": "להטוט-7",
        "code": "MD-530G",
        "category_he": "מסוק סיור קל ותצפית חמושה",
        "engine_model": "1 × Rolls-Royce 250-C30R/3M",
        "crew_min": "טייס מפקד + טייס משנה/תצפיתן",
        "length_m": "9.83 m",
        "fuselage_m": "7.52 m",
        "width_m": "1.96 m",
        "height_m": "2.68 m",
        "rotor_or_span_label": "קוטר רוטור ראשי",
        "rotor_or_span_m": "8.35 m",
        "mtow_lb": "3,750 lb",
        "vne_kt": "152K",
        "oei_speed_kt": "אוטורוטציה 68K (חד-מנועי)",
        "nr_cont": "99-101%",
        "nr_trans": "101-104%",
        "tgt_takeoff_12s": "843°C",
        "tgt_30min": "779°C",
        "tgt_cont": "738°C",
        "ng_cont": "0-101.5%",
        "ng_12s": "104.8%",
        "hyd_main_psi": "1,450 PSI",
        "apu_accum_min_psi": "ללא APU (התנעה חשמלית ישירה)",
        "rotor_brake_park_psi": "280-340 PSI",
        "rotor_brake_stop_psi": "115-132 PSI",
        "min_fuel_lb": "95 lb",
        "fuel_press_refuel_psi": "תדלוק בכובד בלבד (ללא תדלוק בלחץ)",
        "max_wind_start_kt": "36K",
        "cargo_hook_lb": "2,000 lb",
        "hoist_max_lb": "לא מותקן",
        "slope_ops_deg": "8°",
        "starter_cooldown_sec": "75 שנ'",
        "elec_batt_spec": "24 VDC / 19 Ah Lead-Crystal",
        "absent": ["יחידת כוח עזר (APU)", "מערכת תדלוק בלחץ חד-נקודתי", "מערכת תדלוק באוויר (AAR)", "קיפול פילון זנב הידראולי"],
    },
    "shimshon_g": {
        "name_he": "שמשון-ג'",
        "code": "C-130J-30",
        "category_he": "מטוס תובלה טקטי ארבע-מנועי טורבו-פרופ",
        "engine_model": "4 × Rolls-Royce AE 2100D3",
        "crew_min": "2 טייסים + פקח העמסה מוסמך",
        "length_m": "34.37 m",
        "fuselage_m": "33.91 m",
        "width_m": "4.34 m",
        "height_m": "11.84 m",
        "rotor_or_span_label": "מוטת כנפיים כוללת",
        "rotor_or_span_m": "40.41 m",
        "mtow_lb": "164,000 lb",
        "vne_kt": "348K",
        "oei_speed_kt": "265K (שלושה מנועים)",
        "nr_cont": "100.0% סל\"ד מדחף קבוע (NP)",
        "nr_trans": "100.0-103.5% סל\"ד מדחף",
        "tgt_takeoff_12s": "884°C",
        "tgt_30min": "848°C",
        "tgt_cont": "804°C",
        "ng_cont": "0-97.8%",
        "ng_12s": "102.9%",
        "hyd_main_psi": "3,020 PSI",
        "apu_accum_min_psi": "2,980 PSI",
        "rotor_brake_park_psi": "מעצור חניה גלגלים 2,150 PSI (כנף קבועה)",
        "rotor_brake_stop_psi": "בלימת חירום Anti-Skid 2,400 PSI",
        "min_fuel_lb": "4,200 lb",
        "fuel_press_refuel_psi": "55 PSI",
        "max_wind_start_kt": "58K",
        "cargo_hook_lb": "רמפת הטלה אחורית 42,000 lb",
        "hoist_max_lb": "כננת העמסה פנימית 12,000 lb",
        "slope_ops_deg": "4.5° שיפוע מסלול",
        "starter_cooldown_sec": "120 שנ'",
        "elec_batt_spec": "24 VDC / 48 Ah NiCd כפול",
        "absent": ["רוטור ראשי ומעצור רוטור", "אוטורוטציה", "מונעי שקיעה ונפנוף"],
    },
    "eitan_rom": {
        "name_he": "איתן-רום",
        "code": "Heron-TP2",
        "category_he": "כטב\"ם סיור אסטרטגי ארוך-שהות בגובה רב",
        "engine_model": "1 × PT6A-67A Turboshaft-Prop",
        "crew_min": "מטיס פנים + מטיס חוץ + מפעיל מטע\"ד בקרון שליטה",
        "length_m": "14.20 m",
        "fuselage_m": "13.85 m",
        "width_m": "2.15 m",
        "height_m": "3.92 m",
        "rotor_or_span_label": "מוטת כנפיים כוללת",
        "rotor_or_span_m": "26.00 m",
        "mtow_lb": "11,950 lb",
        "vne_kt": "224K",
        "oei_speed_kt": "גלישה מיטבית 108K (חד-מנועי)",
        "nr_cont": "1,700 RPM מדחף שיוט",
        "nr_trans": "1,900 RPM מדחף המראה",
        "tgt_takeoff_12s": "835°C",
        "tgt_30min": "795°C",
        "tgt_cont": "764°C",
        "ng_cont": "0-101.8%",
        "ng_12s": "104.2%",
        "hyd_main_psi": "1,850 PSI (כני נסע ובלמים)",
        "apu_accum_min_psi": "ללא APU (הנעה מעגלת GPU קרקעית)",
        "rotor_brake_park_psi": "מעצור גלגלים חשמלי-הידראולי 1,180 PSI",
        "rotor_brake_stop_psi": "בלימת מסלול אוטונומית 960 PSI",
        "min_fuel_lb": "260 lb",
        "fuel_press_refuel_psi": "38 PSI",
        "max_wind_start_kt": "32K (רוח צד מרבית 18K)",
        "cargo_hook_lb": "נקודות תלייה תחת הכנף 2,200 lb",
        "hoist_max_lb": "לא רלוונטי (כלי בלתי מאויש)",
        "slope_ops_deg": "2.5° שיפוע מסלול",
        "starter_cooldown_sec": "80 שנ'",
        "elec_batt_spec": "28 VDC / 52 Ah Li-Ion חירום מערכות טיסה",
        "absent": ["מערכת חמצן לצוות OBOGS/LOX", "כיסא מפלט", "משקפי ראיית לילה בתא טייס", "מנוף חילוץ ללוחמים"],
    },
    "tanshemet_b": {
        "name_he": "תנשמת-ב'",
        "code": "MV-22B",
        "category_he": "כלי טיס מטה-רוטור לתובלה מיוחדת ארוכת-טווח",
        "engine_model": "2 × Rolls-Royce AE 1107C",
        "crew_min": "2 טייסים + 2 מכונאים מוטסים",
        "length_m": "17.50 m",
        "fuselage_m": "17.48 m",
        "width_m": "8.58 m",
        "height_m": "6.73 m",
        "rotor_or_span_label": "מוטת קצות פרופלור-רוטור",
        "rotor_or_span_m": "25.78 m",
        "mtow_lb": "52,600 lb (אנכי) / 57,000 lb (ריצה קצרה)",
        "vne_kt": "275K (מצב מטוס) / 110K (נאסל אנכי)",
        "oei_speed_kt": "190K (שיוט חד-מנועי בגל הינע מקושר)",
        "nr_cont": "84% מצב מטוס / 100% מצב מסוק",
        "nr_trans": "100-104.5% במעבר נאסל",
        "tgt_takeoff_12s": "932°C",
        "tgt_30min": "876°C",
        "tgt_cont": "828°C",
        "ng_cont": "0-98.7%",
        "ng_12s": "103.9%",
        "hyd_main_psi": "5,000 PSI",
        "apu_accum_min_psi": "3,450 PSI",
        "rotor_brake_park_psi": "740-880 PSI",
        "rotor_brake_stop_psi": "310-350 PSI",
        "min_fuel_lb": "1,120 lb",
        "fuel_press_refuel_psi": "56 PSI",
        "max_wind_start_kt": "48K",
        "cargo_hook_lb": "15,000 lb (וו כפול)",
        "hoist_max_lb": "610 lb",
        "slope_ops_deg": "9°",
        "starter_cooldown_sec": "85 שנ'",
        "elec_batt_spec": "28 VDC / 50 Ah Sealed-NiCd",
        "absent": ["רוטור זנב אחורי נפרד", "מבער אחורי סילוני", "נחיתה אמפיבית על פני המים"],
    },
    "duchifat_9": {
        "name_he": "דוכיפת-9",
        "code": "AW-139M",
        "category_he": "מסוק חילוץ, פינוי וסיור דו-מנועי בינוני",
        "engine_model": "2 × Pratt & Whitney PT6C-67C",
        "crew_min": "2 טייסים + מכונאי מוטס + חובש/רופא מוטס",
        "length_m": "16.66 m",
        "fuselage_m": "13.53 m",
        "width_m": "4.22 m",
        "height_m": "4.98 m",
        "rotor_or_span_label": "קוטר רוטור ראשי",
        "rotor_or_span_m": "13.80 m",
        "mtow_lb": "14,990 lb",
        "vne_kt": "167K",
        "oei_speed_kt": "126K",
        "nr_cont": "100-102%",
        "nr_trans": "102-106.5%",
        "tgt_takeoff_12s": "918°C",
        "tgt_30min": "856°C",
        "tgt_cont": "808°C",
        "ng_cont": "0-99.8%",
        "ng_12s": "104.5%",
        "hyd_main_psi": "3,080 PSI",
        "apu_accum_min_psi": "ללא APU נפרד (התנעה חשמלית/הידראולית 2,720 PSI)",
        "rotor_brake_park_psi": "430-530 PSI",
        "rotor_brake_stop_psi": "152-176 PSI",
        "min_fuel_lb": "295 lb",
        "fuel_press_refuel_psi": "48 PSI",
        "max_wind_start_kt": "44K",
        "cargo_hook_lb": "4,850 lb",
        "hoist_max_lb": "605 lb",
        "slope_ops_deg": "10.5°",
        "starter_cooldown_sec": "55 שנ'",
        "elec_batt_spec": "24 VDC / 40 Ah NiCd-HighRate",
        "absent": ["מוט תדלוק באוויר (AAR Probe)", "מכ\"ם בקרת אש לטילים על-קוליים", "רמפת רכב אחורית"],
    },
    "kochav_shachar": {
        "name_he": "כוכב-שחר",
        "code": "Hermes-950",
        "category_he": "כטב\"ם סיור וממסר טקטי בינוני-גובה",
        "engine_model": "1 × Rotax 916 iS Turbo-Injected",
        "crew_min": "מטיס קרון + מפעיל מטע\"ד וציון לייזר",
        "length_m": "8.54 m",
        "fuselage_m": "8.32 m",
        "width_m": "1.48 m",
        "height_m": "2.34 m",
        "rotor_or_span_label": "מוטת כנפיים כוללת",
        "rotor_or_span_m": "15.60 m",
        "mtow_lb": "2,780 lb",
        "vne_kt": "136K",
        "oei_speed_kt": "גלישה מיטבית 72K (חד-מנועי)",
        "nr_cont": "5,200 RPM מנוע / 2,140 RPM מדחף",
        "nr_trans": "5,800 RPM מנוע בהמראה",
        "tgt_takeoff_12s": "872°C (EGT פליטה)",
        "tgt_30min": "832°C (EGT)",
        "tgt_cont": "798°C (EGT)",
        "ng_cont": "לחץ סעפת מרבי 41.5 inHg",
        "ng_12s": "לחץ סעפת המראה 45.2 inHg",
        "hyd_main_psi": "1,280 PSI (מעצורי גלגלים וקיפול כן קדמי)",
        "apu_accum_min_psi": "ללא APU (חיבור מתח קרקעי 28 VDC)",
        "rotor_brake_park_psi": "מעצור חניה מכאני-הידראולי 840 PSI",
        "rotor_brake_stop_psi": "בלימה דיפרנציאלית 720 PSI",
        "min_fuel_lb": "64 lb",
        "fuel_press_refuel_psi": "תדלוק מבוקר 22 PSI",
        "max_wind_start_kt": "28K (רוח צד 15K)",
        "cargo_hook_lb": "4 מתלי כנף קלים עד 680 lb סה\"כ",
        "hoist_max_lb": "לא רלוונטי (כטב\"ם)",
        "slope_ops_deg": "2.0° שיפוע מסלול",
        "starter_cooldown_sec": "40 שנ'",
        "elec_batt_spec": "28 VDC / 26 Ah LiFePO4 כפול",
        "absent": ["תא טייס מאויש ומערכת OBOGS", "יחידת כוח עזר APU", "וו מטען חיצוני למסוקים"],
    },
    "tzofit_al": {
        "name_he": "צופית-על",
        "code": "B-350ER",
        "category_he": "מטוס סיור, חוזי ומודיעין דו-מנועי טורבו-פרופ",
        "engine_model": "2 × Pratt & Whitney PT6A-60A",
        "crew_min": "2 טייסים + 2 מפעילי מערכות מודיעין",
        "length_m": "14.22 m",
        "fuselage_m": "13.94 m",
        "width_m": "1.92 m",
        "height_m": "4.37 m",
        "rotor_or_span_label": "מוטת כנפיים כוללת",
        "rotor_or_span_m": "17.65 m",
        "mtow_lb": "16,500 lb",
        "vne_kt": "263K (VMO) / 0.58 Mach",
        "oei_speed_kt": "182K (שיוט על מנוע יחיד עם הנצה)",
        "nr_cont": "1,450-1,700 RPM מדחף",
        "nr_trans": "1,700 RPM בהמראה",
        "tgt_takeoff_12s": "820°C (ITT)",
        "tgt_30min": "785°C (ITT)",
        "tgt_cont": "768°C (ITT)",
        "ng_cont": "0-101.2%",
        "ng_12s": "104.0%",
        "hyd_main_psi": "2,775 PSI",
        "apu_accum_min_psi": "ללא APU (התנעה ממצבר פנימי או GPU)",
        "rotor_brake_park_psi": "מעצור חניה גלגלים 1,640 PSI",
        "rotor_brake_stop_psi": "בלימת מסלול מרבית 1,890 PSI",
        "min_fuel_lb": "520 lb",
        "fuel_press_refuel_psi": "42 PSI",
        "max_wind_start_kt": "40K (רוח צד בנחיתה 25K)",
        "cargo_hook_lb": "פוד גחון קבוע 1,150 lb (ללא וו הטלה)",
        "hoist_max_lb": "לא מותקן",
        "slope_ops_deg": "3.0° שיפוע מסלול",
        "starter_cooldown_sec": "70 שנ'",
        "elec_batt_spec": "24 VDC / 42 Ah Lead-Acid Sealed",
        "absent": ["רוטור ראשי וזנב", "יחידת כוח עזר APU פנימית", "מערכת תדלוק באוויר"],
    },
    "lavi_m": {
        "name_he": "לביא-מ'",
        "code": "M-346FA",
        "category_he": "מטוס הדרכה מתקדם ותקיפה קלה דו-סילוני",
        "engine_model": "2 × Honeywell F124-GA-200",
        "crew_min": "טייס יחיד או חניך + מדריך בכיסאות מפלט MK-16",
        "length_m": "11.49 m",
        "fuselage_m": "11.12 m",
        "width_m": "2.18 m",
        "height_m": "4.76 m",
        "rotor_or_span_label": "מוטת כנפיים כוללת",
        "rotor_or_span_m": "9.72 m",
        "mtow_lb": "22,928 lb",
        "vne_kt": "590K / 1.15 Mach בצלילה מבוקרת",
        "oei_speed_kt": "295K (שיוט חד-מנועי)",
        "nr_cont": "72-96.5% N1 מניפה",
        "nr_trans": "96.5-101.2% N1 מרבי",
        "tgt_takeoff_12s": "908°C (ITT)",
        "tgt_30min": "866°C (ITT)",
        "tgt_cont": "834°C (ITT)",
        "ng_cont": "0-98.9% N2",
        "ng_12s": "101.6% N2",
        "hyd_main_psi": "3,950 PSI (שתי מערכות עצמאיות)",
        "apu_accum_min_psi": "3,280 PSI (מצבר התנעת GTS/APU)",
        "rotor_brake_park_psi": "מעצור חניה ומעצור חירום גלגלים 2,620 PSI",
        "rotor_brake_stop_psi": "בלימת Anti-Skid 2,950 PSI",
        "min_fuel_lb": "680 lb",
        "fuel_press_refuel_psi": "52 PSI",
        "max_wind_start_kt": "46K (רוח צד מרבית 28K)",
        "cargo_hook_lb": "7 נקודות תלייה חיצוניות 6,600 lb סה\"כ",
        "hoist_max_lb": "וו עצירה למסלול (Arresting Hook) — ללא מנוף חילוץ",
        "slope_ops_deg": "2.8° שיפוע מסלול",
        "starter_cooldown_sec": "95 שנ'",
        "elec_batt_spec": "28 VDC / 29 Ah NiCd חירום + OBOGS",
        "absent": ["מבער אחורי (Afterburner)", "רוטור ראשי", "מנוף חילוץ לכבל פלדה"],
    },
}

# Exact 100 curated documents: 60 dev + 40 holdout = 100 docs; 25 short (10-35p), 50 medium (60-140p), 25 long (160-350p).
DOC_SPECS: list[dict[str, Any]] = [
    # --- DOMAIN 1: aviation_platforms (18 docs: 11 dev, 7 holdout | 5L, 9M, 4S) ---
    {"num": 1, "slug": "yanshuf-m-data-limits", "domain": "aviation_platforms", "split": "dev", "bucket": "medium", "pages": 76,
     "title": "ינשוף-מ' (UH-60M) — נתונים ומגבלות תפעול", "code": "IAF-FM-UH60M-01", "date": "נובמבר 2023", "platform": "yanshuf_m", "style": "limits"},
    {"num": 2, "slug": "yanshuf-m-emergency-procedures", "domain": "aviation_platforms", "split": "dev", "bucket": "medium", "pages": 86,
     "title": "ינשוף-מ' (UH-60M) — נהלי חירום (בד\"ח אדום/צהוב)", "code": "IAF-EP-UH60M-02", "date": "אפריל 2024", "platform": "yanshuf_m", "style": "emergency"},
    {"num": 3, "slug": "yasur-2025-flight-manual", "domain": "aviation_platforms", "split": "dev", "bucket": "long", "pages": 316,
     "title": "יסעור-2025 (CH-53K) — ספר מטוס, ביצועים ומגבלות", "code": "IAF-FCOM-CH53K-01", "date": "ינואר 2025", "platform": "yasur_2025", "style": "fcom"},
    {"num": 4, "slug": "yasur-2025-sling-cargo-directive", "domain": "aviation_platforms", "split": "dev", "bucket": "short", "pages": 24,
     "title": "יסעור-2025 — הוראת הטסת מטען חיצוני ותדלוק באוויר", "code": "IAF-OD-CH53K-14", "date": "פברואר 2025", "platform": "yasur_2025", "style": "directive"},
    {"num": 5, "slug": "saraf-d-data-limits", "domain": "aviation_platforms", "split": "dev", "bucket": "medium", "pages": 80,
     "title": "שרף-ד' (AH-64E) — נתונים ומגבלות טיסה וחימוש", "code": "IAF-FM-AH64E-01", "date": "אוגוסט 2024", "platform": "saraf_d", "style": "limits"},
    {"num": 6, "slug": "saraf-d-emergency-procedures", "domain": "aviation_platforms", "split": "dev", "bucket": "medium", "pages": 94,
     "title": "שרף-ד' (AH-64E) — נהלי חירום ובד\"ח מערכות היגוי והנעה", "code": "IAF-EP-AH64E-02", "date": "אוקטובר 2024", "platform": "saraf_d", "style": "emergency"},
    {"num": 7, "slug": "atalef-yam-maritime-manual", "domain": "aviation_platforms", "split": "dev", "bucket": "long", "pages": 242,
     "title": "עטלף-ים (AS-565M3) — ספר תפעול ימי, נחיתות סיפון וחירום", "code": "IAF-FCOM-AS565-01", "date": "מאי 2024", "platform": "atalef_yam", "style": "fcom"},
    {"num": 8, "slug": "lahatut-7-data-limits", "domain": "aviation_platforms", "split": "dev", "bucket": "medium", "pages": 64,
     "title": "להטוט-7 (MD-530G) — נתונים, מגבלות ונהלי חירום", "code": "IAF-FM-MD530-01", "date": "יוני 2023", "platform": "lahatut_7", "style": "limits"},
    {"num": 9, "slug": "shimshon-g-flight-manual", "domain": "aviation_platforms", "split": "dev", "bucket": "long", "pages": 342,
     "title": "שמשון-ג' (C-130J-30) — ספר צוות אוויר, מגבלות וביצועים", "code": "IAF-FCOM-C130J-01", "date": "דצמבר 2024", "platform": "shimshon_g", "style": "fcom"},
    {"num": 10, "slug": "eitan-rom-uav-operations", "domain": "aviation_platforms", "split": "dev", "bucket": "medium", "pages": 98,
     "title": "איתן-רום (Heron-TP2) — ספר הפעלה, מגבלות וקישוריות קרקע", "code": "IAF-UAV-HTP2-01", "date": "ספטמבר 2024", "platform": "eitan_rom", "style": "limits"},
    {"num": 11, "slug": "eitan-rom-cold-weather-addendum", "domain": "aviation_platforms", "split": "dev", "bucket": "short", "pages": 19,
     "title": "איתן-רום — תוספת הפעלה בתנאי התקרחות ורוחות גזירה", "code": "IAF-ADD-HTP2-07", "date": "ינואר 2025", "platform": "eitan_rom", "style": "directive"},
    {"num": 12, "slug": "tanshemet-b-flight-manual", "domain": "aviation_platforms", "split": "holdout", "bucket": "long", "pages": 302,
     "title": "תנשמת-ב' (MV-22B) — ספר מטוס, מעברי נאסל ומגבלות מעטפת", "code": "IAF-FCOM-MV22B-01", "date": "נובמבר 2024", "platform": "tanshemet_b", "style": "fcom"},
    {"num": 13, "slug": "tanshemet-b-emergency-checklist", "domain": "aviation_platforms", "split": "holdout", "bucket": "short", "pages": 29,
     "title": "תנשמת-ב' (MV-22B) — בד\"ח חירום מרוכז לצוות אוויר", "code": "IAF-EP-MV22B-03", "date": "ינואר 2025", "platform": "tanshemet_b", "style": "emergency"},
    {"num": 14, "slug": "duchifat-9-data-limits", "domain": "aviation_platforms", "split": "holdout", "bucket": "medium", "pages": 78,
     "title": "דוכיפת-9 (AW-139M) — נתונים ומגבלות תפעול וחילוץ", "code": "IAF-FM-AW139-01", "date": "מרץ 2024", "platform": "duchifat_9", "style": "limits"},
    {"num": 15, "slug": "duchifat-9-emergency-procedures", "domain": "aviation_platforms", "split": "holdout", "bucket": "medium", "pages": 88,
     "title": "דוכיפת-9 (AW-139M) — נהלי חירום (בד\"ח אדום/צהוב)", "code": "IAF-EP-AW139-02", "date": "יולי 2024", "platform": "duchifat_9", "style": "emergency"},
    {"num": 16, "slug": "kochav-shachar-uav-manual", "domain": "aviation_platforms", "split": "holdout", "bucket": "medium", "pages": 70,
     "title": "כוכב-שחר (Hermes-950) — ספר נתונים, מגבלות ונהלי חירום", "code": "IAF-UAV-H950-01", "date": "אוגוסט 2024", "platform": "kochav_shachar", "style": "limits"},
    {"num": 17, "slug": "tzofit-al-operations-manual", "domain": "aviation_platforms", "split": "holdout", "bucket": "long", "pages": 260,
     "title": "צופית-על (B-350ER) — ספר תפעול, ביצועים ומערכות משימה", "code": "IAF-FCOM-B350-01", "date": "אוקטובר 2024", "platform": "tzofit_al", "style": "fcom"},
    {"num": 18, "slug": "lavi-m-quick-limits", "domain": "aviation_platforms", "split": "holdout", "bucket": "short", "pages": 31,
     "title": "לביא-מ' (M-346FA) — קובץ מגבלות מעטפת ונתוני חירום מהירים", "code": "IAF-QRH-M346-01", "date": "פברואר 2025", "platform": "lavi_m", "style": "limits"},

    # --- DOMAIN 2: avionics_radar_comm (12 docs: 7 dev, 5 holdout | 3L, 6M, 3S) ---
    {"num": 19, "slug": "ofek-7-aesa-radar-manual", "domain": "avionics_radar_comm", "split": "dev", "bucket": "long", "pages": 278,
     "title": "מכ\"ם מערך מופע אופק-7 — ספר תפעול, תדרים ותחזוקת אוויוניקה", "code": "AV-RDR-OFEK7-01", "date": "ספטמבר 2024", "system": "מכ\"ם אופק-7 (AESA X-Band)"},
    {"num": 20, "slug": "barkan-sdr-tactical-radio", "domain": "avionics_radar_comm", "split": "dev", "bucket": "medium", "pages": 80,
     "title": "מקמ\"ש מוצפן ברקן-UHF/VHF — נתונים, דילוג תדר וקודי תקלות", "code": "AV-COM-BRKN-02", "date": "יוני 2024", "system": "מקמ\"ש ברקן-SDR"},
    {"num": 21, "slug": "magen-5-iff-transponder", "domain": "avionics_radar_comm", "split": "dev", "bucket": "medium", "pages": 64,
     "title": "מערכת זע\"ט מגן-5 (Mode-5/S) — מדריך תדרים, הצפנה ומצבי חירום", "code": "AV-IFF-MGN5-01", "date": "אפריל 2024", "system": "משיב זע\"ט מגן-5"},
    {"num": 22, "slug": "matzpen-9-ins-gps-nav", "domain": "avionics_radar_comm", "split": "dev", "bucket": "long", "pages": 198,
     "title": "מערכת ניווט אינרציאלית מצפן-9 — כיול ג'ירו לייזר, EGI ומצבי חסימה", "code": "AV-NAV-MTZP9-01", "date": "נובמבר 2024", "system": "מערכת ניווט מצפן-9"},
    {"num": 23, "slug": "netz-spectrum-ew-suite", "domain": "avionics_radar_comm", "split": "dev", "bucket": "medium", "pages": 96,
     "title": "חליפת לוחמה אלקטרונית נץ-ספקטרום — גילוי מכ\"ם, שיבוש והפלטת מוץ/נורים", "code": "AV-EW-NETZ-03", "date": "דצמבר 2024", "system": "חליפת ל\"א נץ-ספקטרום"},
    {"num": 24, "slug": "shalevet-datalink-freq-bulletin", "domain": "avionics_radar_comm", "split": "dev", "bucket": "short", "pages": 18,
     "title": "עורק נתונים טקטי שלהבת-Link — הוראת הקצאת תדרים וסנכרון חריצי זמן", "code": "AV-DL-SHLV-11", "date": "ינואר 2025", "system": "עורק שלהבת-Link"},
    {"num": 25, "slug": "fcc-400-autopilot-bite-codes", "domain": "avionics_radar_comm", "split": "dev", "bucket": "short", "pages": 26,
     "title": "מחשב בקרת טיסה FCC-400 — אוגדן קודי BITE ומצבי גיבוי SAS", "code": "AV-FCC-400-09", "date": "פברואר 2025", "system": "מחשב בקרת טיסה FCC-400"},
    {"num": 26, "slug": "sufa-x-multimode-radar", "domain": "avionics_radar_comm", "split": "holdout", "bucket": "long", "pages": 268,
     "title": "מכ\"ם רב-משימתי סופה-X — ספר הנדסה, מוליכי גלים וקודי שגיאה", "code": "AV-RDR-SUFAX-01", "date": "אוקטובר 2024", "system": "מכ\"ם סופה-X"},
    {"num": 27, "slug": "karish-4-maritime-radar", "domain": "avionics_radar_comm", "split": "holdout", "bucket": "medium", "pages": 74,
     "title": "מכ\"ם סיור ימי כריש-4 — עקיבת מטרות שטח, SAR ומצבי EMCON", "code": "AV-RDR-KRSH4-02", "date": "מאי 2024", "system": "מכ\"ם ימי כריש-4"},
    {"num": 28, "slug": "ein-netz-eo-ir-payload", "domain": "avionics_radar_comm", "split": "holdout", "bucket": "medium", "pages": 88,
     "title": "מטע\"ד אלקטרו-אופטי עין-נץ — קירור גלאי IR, ציין לייזר וייצוב קו ראייה", "code": "AV-EO-EINNTZ-01", "date": "יולי 2024", "system": "מטע\"ד עין-נץ EO/IR"},
    {"num": 29, "slug": "raam-satcom-ku-terminal", "domain": "avionics_radar_comm", "split": "holdout", "bucket": "medium", "pages": 62,
     "title": "מסוף תקשורת לוויינית מוטס רעם-Ku — מגבלות הספק, עקיבת אנטנה וגיבוי", "code": "AV-SAT-RAAM-04", "date": "ינואר 2025", "system": "מסוף לווייני רעם-Ku"},
    {"num": 30, "slug": "avionics-bus-1553b-quickref", "domain": "avionics_radar_comm", "split": "holdout", "bucket": "short", "pages": 22,
     "title": "אפיק נתונים MIL-STD-1553B ו-ARINC-429 — מדריך תקלות תזמון וטרמינציה", "code": "AV-BUS-1553-05", "date": "מרץ 2025", "system": "אפיק אוויוניקה 1553B"},

    # --- DOMAIN 3: mechanical_hydraulic_maint (13 docs: 8 dev, 5 holdout | 4L, 6M, 3S) ---
    {"num": 31, "slug": "main-gearbox-overhaul-manual", "domain": "mechanical_hydraulic_maint", "split": "dev", "bucket": "long", "pages": 328,
     "title": "ממסר ראשי ותמסורת זנב — ספר תחזוקה, מרווחי סבסוב ושיפוץ דרג ב'/ד'", "code": "MNT-XMSN-001", "date": "אוגוסט 2024", "system": "ממסר ראשי ותמסורת זנב"},
    {"num": 32, "slug": "hydraulic-3000psi-servo-maint", "domain": "mechanical_hydraulic_maint", "split": "dev", "bucket": "long", "pages": 210,
     "title": "מערכת הידראולית 3000 PSI — תחזוקת משאבות, מפעילי סרוו ומצברי לחץ", "code": "MNT-HYD-3000-02", "date": "ספטמבר 2024", "system": "מערכת הידראולית 3000 PSI"},
    {"num": 33, "slug": "t700-turbine-hot-section-insp", "domain": "mechanical_hydraulic_maint", "split": "dev", "bucket": "medium", "pages": 108,
     "title": "מנוע טורבו-ציר סדרת T700/701D — בדיקות בורוסקופ, להבי טורבינה וחטיבה חמה", "code": "MNT-ENG-T700-04", "date": "נובמבר 2024", "system": "חטיבה חמה מנוע T700"},
    {"num": 34, "slug": "landing-gear-struts-brakes", "domain": "mechanical_hydraulic_maint", "split": "dev", "bucket": "medium", "pages": 72,
     "title": "כני נסע, משככים הידרו-פנאומטיים ומעצורי גלגלים — מילוי חנקן ושחיקה", "code": "MNT-LDG-STRT-03", "date": "מאי 2024", "system": "כני נסע ומעצורי גלגלים"},
    {"num": 35, "slug": "ndt-ultrasonic-eddy-rotor", "domain": "mechanical_hydraulic_maint", "split": "dev", "bucket": "medium", "pages": 84,
     "title": "בדיקות אל-הרס NDT — אולטרסאונד וזרמי ערבולת ללהבי רוטור ושלדה", "code": "MNT-NDT-RTR-06", "date": "אוקטובר 2024", "system": "מערך בדיקות אל-הרס NDT"},
    {"num": 36, "slug": "soap-oil-spectrometry-guide", "domain": "mechanical_hydraulic_maint", "split": "dev", "bucket": "medium", "pages": 62,
     "title": "ניתוח ספקטרומטרי לשמנים (SOAP) וגלאי שבבים מגנטיים — ערכי סף לפסילה", "code": "MNT-OIL-SOAP-02", "date": "יולי 2024", "system": "מעבדת שמנים SOAP וגלאי שבבים"},
    {"num": 37, "slug": "master-torque-fastener-tables", "domain": "mechanical_hydraulic_maint", "split": "dev", "bucket": "short", "pages": 28,
     "title": "טבלאות אב למומנטי סגירה, חוטי אבטחה ומחברים תעופתיים", "code": "MNT-TRQ-STD-08", "date": "ינואר 2025", "system": "מחברים ומומנטי סגירה"},
    {"num": 38, "slug": "rotor-brake-caliper-directive", "domain": "mechanical_hydraulic_maint", "split": "dev", "bucket": "short", "pages": 15,
     "title": "הוראת אחזקה — בדיקת עובי רפידות, דיסק וקליפר מעצור רוטור", "code": "MNT-DIR-RBRK-12", "date": "פברואר 2025", "system": "קליפר מעצור רוטור"},
    {"num": 39, "slug": "ct7-compressor-depot-manual", "domain": "mechanical_hydraulic_maint", "split": "holdout", "bucket": "long", "pages": 288,
     "title": "מנוע טורבו-ציר CT7-8E — ספר שיפוץ מדחס צירי, מסבים ראשיים ואיזון דינמי", "code": "MNT-ENG-CT7-01", "date": "דצמבר 2024", "system": "מדחס ומסבי מנוע CT7-8E"},
    {"num": 40, "slug": "hydraulic-4000psi-highpress", "domain": "mechanical_hydraulic_maint", "split": "holdout", "bucket": "long", "pages": 184,
     "title": "מערכת הידראולית 4000/5000 PSI בלחץ גבוה — צנרת טיטניום, אטמים וניקוז אוויר", "code": "MNT-HYD-HP-01", "date": "אוקטובר 2024", "system": "מערכת הידראולית לחץ גבוה"},
    {"num": 41, "slug": "rescue-hoist-cable-rigging", "domain": "mechanical_hydraulic_maint", "split": "holdout", "bucket": "medium", "pages": 68,
     "title": "מנוף חילוץ חיצוני וכבל פלדה — תחזוקה, מצמד החלקה, מעצור ופירוטכניקת חיתוך", "code": "MNT-HST-CBL-05", "date": "יוני 2024", "system": "מנוף חילוץ חיצוני"},
    {"num": 42, "slug": "composite-airframe-repair", "domain": "mechanical_hydraulic_maint", "split": "holdout", "bucket": "medium", "pages": 94,
     "title": "תיקון מבנים מרוכבים — סיבי פחמן, כוורת ארמיד והקשיה בוואקום", "code": "MNT-CMP-RPR-03", "date": "נובמבר 2024", "system": "מבנים מרוכבים תעופתיים"},
    {"num": 43, "slug": "pneumatic-bleed-valve-check", "domain": "mechanical_hydraulic_maint", "split": "holdout", "bucket": "short", "pages": 21,
     "title": "בד\"ח כיול ובדיקת דליפות בשסתומי הקזת אוויר BLEED ומערכת Anti-Ice", "code": "MNT-PNU-BLD-09", "date": "מרץ 2025", "system": "שסתומי BLEED פנאומטיים"},

    # --- DOMAIN 4: ground_safety_hazmat_fire (12 docs: 7 dev, 5 holdout | 3L, 6M, 3S) ---
    {"num": 44, "slug": "flightline-apron-ground-safety", "domain": "ground_safety_hazmat_fire", "split": "dev", "bucket": "long", "pages": 216,
     "title": "ספר בטיחות קרקע — רחבות חניה, גרירת כלי טיס, עגלות שירות והנעה", "code": "SAF-GND-APR-01", "date": "אוגוסט 2024", "system": "בטיחות רחבת טיסה וגרירה"},
    {"num": 45, "slug": "hangar-fire-suppression-novec", "domain": "ground_safety_hazmat_fire", "split": "dev", "bucket": "long", "pages": 176,
     "title": "מערכות כיבוי אש אוטומטיות בהאנגרים ובתאי מנוע — Novec-1230, הלון וקצף", "code": "SAF-FIR-HNG-02", "date": "אוקטובר 2024", "system": "מערכות כיבוי אש האנגר ומנוע"},
    {"num": 46, "slug": "hydrazine-h70-emergency-sop", "domain": "ground_safety_hazmat_fire", "split": "dev", "bucket": "medium", "pages": 66,
     "title": "נוהל חירום לחשיפה ודליפת הידרזין H-70 — מיגון נשימתי, נטרול וטיהור", "code": "SAF-HZM-H70-01", "date": "מאי 2024", "system": "צוות תגובה לדליפת הידרזין H-70"},
    {"num": 47, "slug": "farp-hot-refueling-safety", "domain": "ground_safety_hazmat_fire", "split": "dev", "bucket": "medium", "pages": 78,
     "title": "בטיחות תדלוק חם בשטח (FARP) — מרווחי הפרדה, הארקות ומניעת התלקחות", "code": "SAF-FUEL-FARP-03", "date": "ספטמבר 2024", "system": "נקודת תדלוק חם קדמית FARP"},
    {"num": 48, "slug": "fod-prevention-rf-laser-zones", "domain": "ground_safety_hazmat_fire", "split": "dev", "bucket": "medium", "pages": 62,
     "title": "מניעת נזקי גופים זרים (FOD) וטווחי בטיחות קרינת מכ\"ם HERP/HERO ולייזר", "code": "SAF-RAD-FOD-04", "date": "דצמבר 2024", "system": "בקרת FOD וקרינת RF/לייזר"},
    {"num": 49, "slug": "lithium-battery-thermal-fire", "domain": "ground_safety_hazmat_fire", "split": "dev", "bucket": "short", "pages": 17,
     "title": "הוראת בטיחות — בלימת בריחה תרמית ושריפה במצברי ליתיום תעופתיים", "code": "SAF-BAT-LITH-15", "date": "ינואר 2025", "system": "טיפול בבריחה תרמית במצברי ליתיום"},
    {"num": 50, "slug": "oxygen-cart-ground-handling", "domain": "ground_safety_hazmat_fire", "split": "dev", "bucket": "short", "pages": 13,
     "title": "בד\"ח בטיחות לעגלות מילוי חמצן גזי ונוזלי (LOX) ברחבת כלי טיס", "code": "SAF-LOX-CRT-08", "date": "פברואר 2025", "system": "עגלות מילוי חמצן LOX/GOX"},
    {"num": 51, "slug": "crash-fire-rescue-arff-manual", "domain": "ground_safety_hazmat_fire", "split": "holdout", "bucket": "long", "pages": 228,
     "title": "ספר כבאות והצלה תעופתית (ARFF) — פריצה לתא טייס, נטרול חופה ופינוי חירום", "code": "SAF-ARFF-OPS-01", "date": "נובמבר 2024", "system": "מערך כבאות והצלה תעופתית ARFF"},
    {"num": 52, "slug": "composite-dust-toxic-smoke", "domain": "ground_safety_hazmat_fire", "split": "holdout", "bucket": "medium", "pages": 70,
     "title": "בטיחות חומ\"ס באירוע התרסקות — סיבי פחמן שרופים, אבק רעיל וייצוב שברים", "code": "SAF-HZM-CMP-05", "date": "יולי 2024", "system": "טיפול בסיבי פחמן שרופים באתר תאונה"},
    {"num": 53, "slug": "fuel-farm-static-grounding", "domain": "ground_safety_hazmat_fire", "split": "holdout", "bucket": "medium", "pages": 82,
     "title": "בטיחות חוות דס\"ל — הארקת חשמל סטטי, מוליכות דלק ובדיקות סינון מים", "code": "SAF-FUEL-FRM-02", "date": "אוקטובר 2024", "system": "חוות מאגרי דס\"ל ומפרידי מים"},
    {"num": 54, "slug": "confined-space-fuel-tank-entry", "domain": "ground_safety_hazmat_fire", "split": "holdout", "bucket": "medium", "pages": 60,
     "title": "נוהל כניסה לחלל מוקף — אוורור, ניטור גזים LEL ועבודה במכלי דלק פנימיים", "code": "SAF-CNF-TNK-06", "date": "ינואר 2025", "system": "עבודה בחלל מוקף ומכלי דלק"},
    {"num": 55, "slug": "halon-afff-foam-quicktable", "domain": "ground_safety_hazmat_fire", "split": "holdout", "bucket": "short", "pages": 20,
     "title": "טבלאות מהירות — ריכוז קצף AFFF, ספיקת תותחי כיבוי ולחצי בקבוקי גז", "code": "SAF-QRH-FOAM-10", "date": "מרץ 2025", "system": "טבלאות קצף AFFF ובקבוקי כיבוי"},

    # --- DOMAIN 5: aviation_medicine_sar (11 docs: 7 dev, 4 holdout | 2L, 6M, 3S) ---
    {"num": 56, "slug": "aeromedical-physiology-obogs", "domain": "aviation_medicine_sar", "split": "dev", "bucket": "long", "pages": 234,
     "title": "רפואת תעופה — פיזיולוגיית גובה, היפוקסיה, מערכות OBOGS ותאי רום", "code": "MED-AERO-OBG-01", "date": "ספטמבר 2024", "system": "רפואת גובה ומחוללי חמצן OBOGS"},
    {"num": 57, "slug": "medevac-icu-inflight-protocol", "domain": "aviation_medicine_sar", "split": "dev", "bucket": "medium", "pages": 94,
     "title": "פינוי רפואי מוטס (MEDEVAC) — פרוטוקול טיפול נמרץ, הנשמה וייצוב בהיטס", "code": "MED-EVAC-ICU-02", "date": "נובמבר 2024", "system": "מערך טיפול נמרץ מוטס MEDEVAC"},
    {"num": 58, "slug": "maritime-csar-hoist-extraction", "domain": "aviation_medicine_sar", "split": "dev", "bucket": "medium", "pages": 76,
     "title": "חילוץ ימי מוטס — נהלי העלאה במנוף בים סוער וטיפול בהיפותרמיה חריפה", "code": "MED-SAR-SEA-03", "date": "יוני 2024", "system": "חילוץ ימי והיפותרמיה"},
    {"num": 59, "slug": "gloc-nvg-spatial-disorient", "domain": "aviation_medicine_sar", "split": "dev", "bucket": "medium", "pages": 64,
     "title": "מגבלות פיזיולוגיות בטיסה — עומסי G, ורטיגו ועייפות בטיסת אמל\"ח לילה NVG", "code": "MED-PHYS-NVG-04", "date": "אוגוסט 2024", "system": "חליפות אנטי-G וכשירות NVG"},
    {"num": 60, "slug": "hyperbaric-chamber-dcs-tables", "domain": "aviation_medicine_sar", "split": "dev", "bucket": "medium", "pages": 80,
     "title": "טבלאות תא לחץ היפרברי — טיפול במחלת דקומפרסיה תעופתית ותסחיף גז", "code": "MED-HYP-DCS-05", "date": "דצמבר 2024", "system": "תא לחץ היפרברי רפואי"},
    {"num": 61, "slug": "aircrew-medication-grounding", "domain": "aviation_medicine_sar", "split": "dev", "bucket": "short", "pages": 23,
     "title": "הוראת רופא תעופתי — תרופות מותרות, חיסונים ותקופות השבתת טיסה מחייבות", "code": "MED-DIR-DRUG-11", "date": "ינואר 2025", "system": "פרמקולוגיה תעופתית וכושרי טיסה"},
    {"num": 62, "slug": "mass-casualty-air-triage-card", "domain": "aviation_medicine_sar", "split": "dev", "bucket": "short", "pages": 14,
     "title": "כרטיס טריאז' מוטס — תעדוף פינוי וחישוב מלאי חמצן באירוע רב-נפגעים", "code": "MED-QRH-TRG-07", "date": "פברואר 2025", "system": "טריאז' מוטס ומאזן חמצן"},
    {"num": 63, "slug": "desert-combat-sar-medical-manual", "domain": "aviation_medicine_sar", "split": "holdout", "bucket": "long", "pages": 222,
     "title": "ספר חילוץ קרבי במדבר (CSAR) — מכת חום, עירוי דם בהיטס וחילוץ תחת אש", "code": "MED-CSAR-DST-01", "date": "אוקטובר 2024", "system": "חילוץ קרבי במדבר וטראומה"},
    {"num": 64, "slug": "cabin-decompression-lox-care", "domain": "aviation_medicine_sar", "split": "holdout", "bucket": "medium", "pages": 68,
     "title": "אובדן דיחוס מהיר בתא — ממירי חמצן נוזלי LOX, מסכות לחץ וברוטראומה", "code": "MED-LOX-DCMP-02", "date": "יולי 2024", "system": "ממירי חמצן LOX ואובדן דיחוס"},
    {"num": 65, "slug": "medical-device-emi-certification", "domain": "aviation_medicine_sar", "split": "holdout", "bucket": "medium", "pages": 60,
     "title": "רישוי מכשור רפואי להטסה — תאימות אלקטרומגנטית EMI, זרמי דליפה וסוללות", "code": "MED-CERT-EMI-06", "date": "ינואר 2025", "system": "רישוי ציוד רפואי מוטס"},
    {"num": 66, "slug": "cold-water-immersion-survival", "domain": "aviation_medicine_sar", "split": "holdout", "bucket": "short", "pages": 25,
     "title": "מדריך הישרדות בנטישה ימית — חליפות ציפה תרמיות, סירות הצלה ומשואות PLB", "code": "MED-SURV-SEA-09", "date": "מרץ 2025", "system": "ציוד הישרדות ונטישה ימית"},

    # --- DOMAIN 6: logistics_supply_munitions (12 docs: 7 dev, 5 holdout | 3L, 6M, 3S) ---
    {"num": 67, "slug": "munitions-bunker-pyro-storage", "domain": "logistics_supply_munitions", "split": "dev", "bucket": "long", "pages": 252,
     "title": "אחסון תחמושת אווירית, נורים ופירוטכניקה (CAD/PAD) בבונקרים מבוקרים", "code": "LOG-MUN-BNK-01", "date": "אוגוסט 2024", "system": "בונקרי תחמושת ופירוטכניקה CAD/PAD"},
    {"num": 68, "slug": "elastomer-avionics-shelflife", "domain": "logistics_supply_munitions", "split": "dev", "bucket": "long", "pages": 172,
     "title": "ניהול אורך חיי מדף — אטמי אלסטומר, צינורות גמישים ומכלולי אוויוניקה באחסנה", "code": "LOG-SHLF-ELS-02", "date": "אוקטובר 2024", "system": "ניהול חיי מדף אלסטומרים ואוויוניקה"},
    {"num": 69, "slug": "air-cargo-463l-tiedown-cg", "domain": "logistics_supply_munitions", "split": "dev", "bucket": "medium", "pages": 90,
     "title": "ריסון מטענים אוויריים — משטחי 463L, שרשראות עיגון וחישובי מרכז כובד", "code": "LOG-CRG-463L-01", "date": "נובמבר 2024", "system": "משטחי הטסה 463L וריסון מטענים"},
    {"num": 70, "slug": "cold-chain-structural-adhesives", "domain": "logistics_supply_munitions", "split": "dev", "bucket": "medium", "pages": 66,
     "title": "שרשרת קירור תעופתית — אחסון דבקים מבניים, שרפי אפוקסי ויריעות פרה-פרג", "code": "LOG-CLD-ADH-03", "date": "יוני 2024", "system": "מקררי שרשרת קירור לחומרים מרוכבים"},
    {"num": 71, "slug": "aog-cannibalization-traceability", "domain": "logistics_supply_munitions", "split": "dev", "bucket": "medium", "pages": 60,
     "title": "נוהל השבתת כלי טיס לחלפים (AOG), קניבליזציה מבוקרת ועקיבות מספרים סידוריים", "code": "LOG-SOP-AOG-04", "date": "דצמבר 2024", "system": "מרכז שליטה AOG ועקיבות חלפים"},
    {"num": 72, "slug": "esd-cleanroom-avionics-packing", "domain": "logistics_supply_munitions", "split": "dev", "bucket": "short", "pages": 18,
     "title": "תקן אריזה מוגנת פריקה אלקטרוסטטית (ESD) ושקיות מחסום לחות לכרטיסים", "code": "LOG-STD-ESD-09", "date": "ינואר 2025", "system": "אריזה מוגנת ESD ובקרת לחות"},
    {"num": 73, "slug": "chaff-flare-lot-recert-directive", "domain": "logistics_supply_munitions", "split": "dev", "bucket": "short", "pages": 12,
     "title": "הוראת חימוש — בדיקת אצוות, ניסוי מדגמי והארכת חיי מדף לנורי הטעיה ומוץ", "code": "LOG-DIR-FLR-14", "date": "פברואר 2025", "system": "רישוי אצוות נורים ומוץ"},
    {"num": 74, "slug": "aviation-supply-depot-handbook", "domain": "logistics_supply_munitions", "split": "holdout", "bucket": "long", "pages": 204,
     "title": "ספר ניהול מרלו\"ג תעופתי — בקרת אקלים, ספירות מלאי ושינוע חומ\"ס אווירי", "code": "LOG-DEP-OPS-01", "date": "ספטמבר 2024", "system": "מרלו\"ג תעופתי מרכזי"},
    {"num": 75, "slug": "external-sling-rigging-hardware", "domain": "logistics_supply_munitions", "split": "holdout", "bucket": "medium", "pages": 74,
     "title": "אביזרי תלייה למטען חוץ — רצועות סינתטיות, שאקלים, סוויבלים וקריטריוני פסילה", "code": "LOG-SLG-HRD-02", "date": "יולי 2024", "system": "אביזרי תלייה ורצועות מטען חוץ"},
    {"num": 76, "slug": "compressed-gas-cylinder-warehousing", "domain": "logistics_supply_munitions", "split": "holdout", "bucket": "medium", "pages": 62,
     "title": "אחסון ושינוע גלילי גז דחוס — חנקן, חמצן תעופתי והליום ובדיקות הידרוסטטיות", "code": "LOG-GAS-CYL-05", "date": "נובמבר 2024", "system": "מחסן גלילי גז דחוס תעופתיים"},
    {"num": 77, "slug": "engine-container-nitrogen-purge", "domain": "logistics_supply_munitions", "split": "holdout", "bucket": "medium", "pages": 64,
     "title": "שימור מנועי טורבינה במכלי משלוח אטומים — ייבוש, מילוי חנקן וחיישני לחות", "code": "LOG-ENG-CNT-06", "date": "ינואר 2025", "system": "מכלי שימור ושינוע מנועים"},
    {"num": 78, "slug": "munitions-qd-separation-tables", "domain": "logistics_supply_munitions", "split": "holdout", "bucket": "short", "pages": 30,
     "title": "טבלאות מרחקי בטיחות כמות-מרחק (QD) לפי נטל חומר נפץ נקי (NEW) וקבוצות תאימות", "code": "LOG-QRH-QD-11", "date": "מרץ 2025", "system": "טבלאות כמות-מרחק QD לתחמושת"},

    # --- DOMAIN 7: it_cyber_airgap (11 docs: 7 dev, 4 holdout | 3L, 5M, 3S) ---
    {"num": 79, "slug": "airgap-halbana-diode-manual", "domain": "it_cyber_airgap", "split": "dev", "bucket": "long", "pages": 194,
     "title": "ספר הלבנת קבצים (CDR) ודיודות נתונים אופטיות לרשתות מבצעיות מבודדות", "code": "CYB-AGP-HLB-01", "date": "אוקטובר 2024", "system": "מערך הלבנה ודיודה חד-כיוונית"},
    {"num": 80, "slug": "tactical-soc-incident-forensics", "domain": "it_cyber_airgap", "split": "dev", "bucket": "long", "pages": 168,
     "title": "נוהל חמ\"ל סייבר (SOC) — זיהוי חריגות, בידוד מקטעי רשת וחקירה פורנזית", "code": "CYB-SOC-IR-02", "date": "נובמבר 2024", "system": "חמ\"ל סייבר SOC ופורנזיקה"},
    {"num": 81, "slug": "pma-mdl-flightline-hardening", "domain": "it_cyber_airgap", "split": "dev", "bucket": "medium", "pages": 76,
     "title": "הקשחת מחשבי אחזקה ניידים (PMA) וטועני נתוני משימה (MDL) ברחבת הטיסה", "code": "CYB-FLT-PMA-03", "date": "אוגוסט 2024", "system": "מחשבי אחזקה PMA וטועני MDL"},
    {"num": 82, "slug": "hsm-comsec-key-zeroize-sop", "domain": "it_cyber_airgap", "split": "dev", "bucket": "medium", "pages": 68,
     "title": "ניהול מחזור חיי מפתחות הצפנה, תאי HSM ונהלי איפוס חירום (ZEROIZE)", "code": "CYB-KEY-HSM-04", "date": "דצמבר 2024", "system": "תאי הצפנה HSM וניהול COMSEC"},
    {"num": 84, "slug": "datacenter-emp-ups-cooling", "domain": "it_cyber_airgap", "split": "dev", "bucket": "medium", "pages": 60,
     "title": "תשתיות אולם שרתים מבודד — מיגון אלקטרומגנטי EMP, מערכות UPS וקירור כפול", "code": "CYB-INF-EMP-05", "date": "ספטמבר 2024", "system": "אולם שרתים ממוגן EMP ומערך UPS"},
    {"num": 85, "slug": "pki-smartcard-firmware-policy", "domain": "it_cyber_airgap", "split": "dev", "bucket": "short", "pages": 27,
     "title": "מדיניות אימות PKI, כרטיסים חכמים וחתימה קריפטוגרפית לקושחת מערכות", "code": "CYB-POL-PKI-08", "date": "ינואר 2025", "system": "תשתית PKI ואימות חתימת קושחה"},
    {"num": 86, "slug": "usb-media-quarantine-checklist", "domain": "it_cyber_airgap", "split": "dev", "bucket": "short", "pages": 11,
     "title": "בד\"ח עמדת קליטה והסגר למדיה נתיקה וזיכרונות טקטיים לפני הלבנה", "code": "CYB-CHK-USB-12", "date": "פברואר 2025", "system": "קיוסק סריקה והסגר מדיה נתיקה"},
    {"num": 87, "slug": "classified-network-arch-manual", "domain": "it_cyber_airgap", "split": "holdout", "bucket": "long", "pages": 180,
     "title": "ארכיטקטורת רשתות מבצעיות מסווגות — הפרדת VLAN, מצפיני קו ושרידות ניתוב", "code": "CYB-NET-ARC-01", "date": "אוקטובר 2024", "system": "ליבת רשת מסווגת ומצפיני קו"},
    {"num": 88, "slug": "siem-audit-log-retention-sop", "domain": "it_cyber_airgap", "split": "holdout", "bucket": "medium", "pages": 72,
     "title": "ניטור SIEM מרכזי — איסוף יומני ביקורת, ספי התראה ושמירת ראיות בלתי-הפיכה", "code": "CYB-SIM-LOG-02", "date": "דצמבר 2024", "system": "מערכת ניטור SIEM וארכיון יומנים"},
    {"num": 89, "slug": "mission-sim-lan-isolation", "domain": "it_cyber_airgap", "split": "holdout", "bucket": "medium", "pages": 60,
     "title": "אבטחת רשתות מאמני טיסה וסימולטורים מקושרים — סינון פרוטוקולי DIS/HLA", "code": "CYB-SIM-LAN-06", "date": "ינואר 2025", "system": "רשת מאמני טיסה מקושרים"},
    {"num": 90, "slug": "diode-fec-throughput-addendum", "domain": "it_cyber_airgap", "split": "holdout", "bucket": "short", "pages": 16,
     "title": "תוספת הנדסית — כוונון תיקון שגיאות קדמי (FEC) וחוצצי שידור בדיודה אופטית", "code": "CYB-ADD-FEC-10", "date": "מרץ 2025", "system": "בקר FEC לדיודה אופטית"},

    # --- DOMAIN 8: training_flighttest_governance (11 docs: 6 dev, 5 holdout | 2L, 6M, 3S) ---
    {"num": 83, "slug": "td-2025-14", "domain": "training_flighttest_governance", "split": "dev", "bucket": "short", "pages": 16,
     "title": "הוראת עדכון טכנית TD-2025-14 — עדכון מגבלות התנעה, פיתול ומעצור רוטור לשנת 2025", "code": "TD-2025-14", "date": "פברואר 2025", "system": "הוראת עדכון טכנית TD-2025-14"},
    {"num": 91, "slug": "flight-test-envelope-governance", "domain": "training_flighttest_governance", "split": "dev", "bucket": "long", "pages": 188,
     "title": "אוגדן ניסויי טיסה — הרחבת מעטפת, טלמטריה בזמן אמת וקריטריוני הפסקת ניסוי", "code": "GOV-FT-ENV-01", "date": "ספטמבר 2024", "system": "מערך ניסויי טיסה וטלמטריה"},
    {"num": 92, "slug": "aircrew-currency-weather-mins", "domain": "training_flighttest_governance", "split": "dev", "bucket": "medium", "pages": 98,
     "title": "כשירות צוותי אוויר — תקופות שמירת רמה, אימוני מאמן ומינימום מזג אוויר", "code": "GOV-TRN-CUR-02", "date": "נובמבר 2024", "system": "ממשל כשירות צוותים ומינימום מז\"א"},
    {"num": 93, "slug": "crm-fatigue-duty-limits", "domain": "training_flighttest_governance", "split": "dev", "bucket": "medium", "pages": 68,
     "title": "ניהול משאבי צוות (CRM) וסיכוני עייפות — מגבלות שעות פעילות ומנוחה מחייבת", "code": "GOV-FRM-CRM-03", "date": "אוגוסט 2024", "system": "ממשל שעות פעילות ומנוחת צוותים"},
    {"num": 94, "slug": "airworthiness-td-release-rules", "domain": "training_flighttest_governance", "split": "dev", "bucket": "medium", "pages": 62,
     "title": "ממשל כשירות אווירית — סיווג הוראות שינוי טכניות (TD) והיתרי טיסה מיוחדים", "code": "GOV-AW-TD-04", "date": "דצמבר 2024", "system": "רשות כשירות אווירית והוראות TD"},
    {"num": 95, "slug": "mishap-board-fdr-cvr-readout", "domain": "training_flighttest_governance", "split": "dev", "bucket": "medium", "pages": 82,
     "title": "חקירת אירועי בטיחות ותאונות — שימור ראיות ונהלי פריקת קופסה שחורה FDR/CVR", "code": "GOV-INV-FDR-05", "date": "ינואר 2025", "system": "וועדות חקירה ופריקת FDR/CVR"},
    {"num": 96, "slug": "operational-flight-governance-manual", "domain": "training_flighttest_governance", "split": "holdout", "bucket": "long", "pages": 164,
     "title": "אוגדן ממשל מבצעי בטייסות — סמכויות אישור משימה, ניהול סיכונים וחריגי הזנקה", "code": "GOV-OPS-SQD-01", "date": "אוקטובר 2024", "system": "ממשל מבצעי ואישורי גיחה"},
    {"num": 97, "slug": "uav-airspace-range-deconfliction", "domain": "training_flighttest_governance", "split": "holdout", "bucket": "medium", "pages": 74,
     "title": "הפרדת תעבורה במטווחי ניסוי — פרוזדורי כטב\"ם, גבהי בטיחות ונוהל אובדן קשר", "code": "GOV-RNG-UAV-02", "date": "נובמבר 2024", "system": "בקרת מטווחים ופרוזדורי כטב\"ם"},
    {"num": 98, "slug": "simulator-fidelity-qualification", "domain": "training_flighttest_governance", "split": "holdout", "bucket": "medium", "pages": 64,
     "title": "הסמכת מאמני טיסה (Level-D) — ספי השהיית תצוגה, תנועה ובדיקות תאימות שנתיות", "code": "GOV-SIM-QLF-03", "date": "ינואר 2025", "system": "הסמכת מאמני טיסה סימולטיביים"},
    {"num": 99, "slug": "td-2025-31-holdout-amendment", "domain": "training_flighttest_governance", "split": "holdout", "bucket": "short", "pages": 21,
     "title": "הוראת עדכון טכנית TD-2025-31 — עדכון מגבלות לחץ הידראולי, קירור וזמני השהייה", "code": "TD-2025-31", "date": "מרץ 2025", "system": "הוראת עדכון טכנית TD-2025-31"},
    {"num": 100, "slug": "night-lowlevel-training-directive", "domain": "training_flighttest_governance", "split": "holdout", "bucket": "short", "pages": 34,
     "title": "הוראת הדרכה — אימוני טיסת לילה בגובה נמוך, מרווחי קרקע ומגבלות תאורת ירח", "code": "GOV-DIR-NLL-12", "date": "פברואר 2025", "system": "אימוני לילה בגובה נמוך"},
]

DOMAIN_CHAPTER_BANKS: dict[str, list[str]] = {
    "aviation_platforms": [
        "ממדים, משקלים ותצורות מבנה",
        "צוות מזערי ומגבלות סל\"ד רוטור/מדחף (NR/NP)",
        "מגבלות מנוע — TGT, NG, שמן ופיתול ממסר ראשי",
        "מתנע, מחזורי התנעה ויחידת כוח עזר (APU)",
        "מערכת הידראולית, סרוו היגוי ומצברי לחץ (ACCUMULATOR)",
        "מהירויות מרביות (VNE), מעטפת תמרון ומגבלות מייצב",
        "מעצור רוטור, מעצורי גלגלים ונועל רוח (GUST LOCK)",
        "מגבלות כני נסע, נחיתה בשיפוע ומשטחים לא מוכנים",
        "מערכת דלק, תדלוק בלחץ וטיסה עם בידונים חיצוניים (ETS)",
        "מערכת חשמל, פסי מתח, מצברים ומפסקי הגנה (CB)",
        "מגבלות עומס, מתלה מטען חיצוני ומנוף חילוץ",
        "מגבלות מזג אוויר, התקרחות (ANTI-ICE), אבק וראות",
        "קודי תקלות מחשב מנוע (DECU/FADEC) וערכי פתיחת BLEED",
        "נוריות אזהרה, התראות קוליות ותצוגות חירום",
        "נהלי חירום מנוע — אש, כשל חד-מנועי ודו-מנועי",
        "נהלי חירום היגוי, תמסורת זנב וכשל הידראולי",
        "נהלי חירום חשמל, עשן בתא ונחיתת אונס",
        "חישובי משקל ואיזון, מומנטים ומרכז כובד (CG)",
        "טבלאות ביצועי ריחוף, טיפוס ושיוט לפי גובה וטמפרטורה",
        "בדיקות לפני טיסה, התנעה, הסעה וכיבוי מבוקר",
        "רשימת ציוד מזערי ליציאה לגיחה (MEL) והיתרי דחייה",
        "מערכות משימה, תקשורת וציוד חילוץ והישרדות",
    ],
    "avionics_radar_comm": [
        "ארכיטקטורת המערכת, מכלולי LRU וממשקי כלי הטיס",
        "תחום תדרים, הקצאת ערוצים ואפנון אותות RF",
        "מוליכי גלים, אנטנה ויחס גלים עומדים (VSWR)",
        "דרישות הספק חשמלי, פסי הזנה ומצברי גיבוי",
        "מערכת קירור אוויר/נוזל ומגבלות טמפרטורת הפעלה",
        "ממשק אפיק נתונים MIL-STD-1553B, ARINC-429 ו-Ethernet",
        "מצבי פעולה מבצעיים, סריקה, עקיבה ותעדוף מטרות",
        "סנכרון זמן, הצפנת ערוץ ודילוג תדר (TRANSEC/COMSEC)",
        "בדיקה עצמית מובנית (BITE) ומילון קודי תקלות הקסדצימליים",
        "מצבי גיבוי מנוונים, חסימה אלקטרונית ודממת אלחוט (EMCON)",
        "נהלי חירום אוויוניים — התחממות יתר, אובדן סנכרון וזליגת RF",
        "כיול מעבדה, צב\"ד ייעודי ואימות רגישות מקלט",
        "בדיקות קו טיסה לפני המראה ואימות אנטנות",
        "בידוד תקלות בדרג א'/ב' והחלפת כרטיסים אלקטרוניים",
        "הגנת ברקים, תאימות אלקטרומגנטית (EMI/EMC) והארקות",
        "טבלאות ניחות כבלים, מחברים ומיפוי פינים",
        "עדכוני קושחה, טעינת קובצי משימה ואימות חתימה",
        "אחסון מכלולי אוויוניקה, הגנת ESD ושינוע מבוקר",
    ],
    "mechanical_hydraulic_maint": [
        "מבנה המכלול, עקרונות פעולה מכאניים ונתיבי העברת כוח",
        "נתונים טכניים, לחצי עבודה, ספיקות וטמפרטורות גבול",
        "מרווחי ביקורת תקופתית לפי שעות פעולה ומחזורי עומס",
        "חומרי סיכה, נוזלים הידראוליים ותקני ניקיון חלקיקים",
        "דיגום שמן ספקטרומטרי (SOAP) ופענוח גלאי שבבים",
        "טבלאות מומנט סגירה, אבטחת ברגים ושימוש במדי מומנט",
        "מרווחי שחיקה, חופש צירי/רדיאלי וגבולות פסילה בדרג ב'",
        "תחזוקת מצברים הידראוליים (ACCUMULATORS) ומילוי חנקן",
        "בדיקות זליגה פנימית וחיצונית בשסתומי סרוו ומפעילים",
        "בדיקות אל-הרס (NDT) — אולטרסאונד, זרמי ערבולת וצבע חודר",
        "בדיקת בורוסקופ ללהבים, תאי בעירה ומעברי קירור",
        "תחזוקת מעצורים, רפידות חיכוך, דיסקים ומנגנוני נעילה",
        "נהלי פירוק, הרכבה ותיאום מכאני (Rigging) על כלי הטיס",
        "החלפת אטמים, טבעות O-Ring וצנרת לחץ גבוה",
        "איזון דינמי, מדידת רעידות וכיול משקולות תיקון",
        "איתור תקלות מכאניות — רעשים, התחממות וירידת לחץ",
        "בדיקות הרצה לאחר תחזוקה וטופסי שחרור לטיסה",
        "שימור מכלולים, אריזה ומניעת שיתוך (קורוזיה)",
    ],
    "ground_safety_hazmat_fire": [
        "מדיניות בטיחות קרקע, תחומי אחריות וסמכויות עצירת פעילות",
        "משטר תנועה ברחבות חניה, גרירת כלי טיס ומרווחי כנף/רוטור",
        "סיווג חומרים מסוכנים תעופתיים וערכי סף חשיפה (TLV/IDLH)",
        "מערכות גילוי וכיבוי אש אוטומטיות בהאנגרים ובתאי אחזקה",
        "סוכני כיבוי — Novec-1230, הלון, קצף AFFF ואבקה יבשה",
        "בטיחות תדלוק רגיל ותדלוק חם בשטח (FARP)",
        "הארקות חשמל סטטי, בדיקת התנגדות ומניעת ניצוצות",
        "טיפול בדליפת הידרזין H-70, דלק סילוני ונוזלים הידראוליים",
        "ציוד מגן אישי (רמות A/B/C), מערכות נשימה ומקלחות חירום",
        "בטיחות עגלות חמצן נוזלי (LOX), חנקן וגלילי לחץ גבוה",
        "אירועי התחממות ובריחה תרמית במצברי ליתיום וניקל-קדמיום",
        "מניעת נזקי גופים זרים (FOD) וסריקות מסלול ורחבה",
        "טווחי בטיחות מקרינת מכ\"ם (HERP/HERO/HERF) ומצייני לייזר",
        "נוהל כניסה לחלל מוקף, אוורור מכלי דלק וניטור חמצן/LEL",
        "היערכות כבאות והצלה תעופתית (ARFF) וחילוץ צוות מתא טייס",
        "בטיחות באתר התרסקות — סיבי פחמן שרופים וחימוש לא-פעל",
        "בדיקות תקופתיות לציוד חירום, גלאי להבה ובקבוקי כיבוי",
        "תחקור אירועי בטיחות קרקע, דיווח מיידי והפקת לקחים",
    ],
    "aviation_medicine_sar": [
        "עקרונות פיזיולוגיית גובה, לחץ חלקי של חמצן וזמן תודעה מועילה (TUC)",
        "מערכות חמצן מוטסות — OBOGS, ממירי LOX ובלוני חירום",
        "זיהוי וטיפול בהיפוקסיה, היפרוונטילציה ואובדן דיחוס מהיר",
        "מחלת דקומפרסיה תעופתית (DCS), ברוטראומה וטבלאות תא לחץ",
        "תאוצות G, מניעת G-LOC ובדיקת חליפות ושסתומי אנטי-G",
        "אוריינטציה מרחבית, ורטיגו ומגבלות פיזיולוגיות בטיסת NVG",
        "תצורת תא פינוי רפואי מוטס (MEDEVAC) וריסון אלונקות וציוד",
        "פרוטוקול הנשמה, מוניטור, דפיברילציה ועירוי בשינויי גובה",
        "תאימות אלקטרומגנטית (EMI) ובטיחות חשמלית למכשור רפואי מוטס",
        "חילוץ קרבי מוטס (CSAR) — נהלי מנוף, סל חילוץ ואבטחת מחלץ",
        "חילוץ ימי במצבי ים סוער וטיפול בהיפותרמיה וטביעה",
        "חילוץ מדברי בתנאי עומס חום קיצוני, התייבשות ומכת חום",
        "טריאז' מוטס באירוע רב-נפגעים וחישוב יתירות חמצן לגיחה",
        "פרמקולוגיה תעופתית — תרופות מאושרות ותקופות השבתת טיסה",
        "עייפות צוותי אוויר, מחזורי שינה והנחיות תזונה ונוזלים",
        "ציוד הישרדות אישי, חליפות ציפה ומשואות איתור חירום",
    ],
    "logistics_supply_munitions": [
        "סיווג פריטי אספקה תעופתיים, עקיבות אצוות ומספרי NSN",
        "תנאי אקלים באחסנה — בקרת טמפרטורה, לחות יחסית וניטור רציף",
        "ניהול חיי מדף (Type I / Type II) לאלסטומרים, אטמים וצנרת",
        "שרשרת קירור והקפאה לדבקים מבניים, פריימרים וחומרי פרה-פרג",
        "אחסון תחמושת אווירית, נורים ורכיבים פירוטכניים (CAD/PAD) בבונקרים",
        "קבוצות תאימות חומרי נפץ וטבלאות מרחקי בטיחות כמות-מרחק (QD/NEW)",
        "הגנת פריקה אלקטרוסטטית (ESD) ואריזת מחסום לחות לכרטיסי אוויוניקה",
        "אחסון, בדיקה הידרוסטטית ושינוע גלילי גז דחוס (חמצן, חנקן, הליום)",
        "שימור מנועים וממסרים במכלי משלוח אטומים תחת חנקן יבש",
        "הכנת מטענים להטסה על משטחי 463L וחישוב עומסי רצפה ומרכז כובד",
        "שרשראות עיגון, רצועות ריסון ומקדמי עומס G בהטסה טקטית",
        "בדיקה ופסילה של אביזרי תלייה, כבלים ושאקלים למטען חיצוני",
        "נוהל השבתת חירום (AOG), תעדוף ניפוק וקניבליזציה מבוקרת",
        "ביקורות מלאי, ניסויי אצווה מדגמיים והארכת תוקף פריטים",
        "שינוע חומרים מסוכנים בהיטס והפרדת מטענים סותרים",
        "נהלי גריטה, השמדת פירוטכניקה פגת-תוקף ותיעוד לוגיסטי",
    ],
    "it_cyber_airgap": [
        "עקרונות הפרדת רשתות פיזית (Air-Gap) ומודל איומי שרשרת אספקה",
        "ארכיטקטורת עמדות הלבנה, סריקה רב-מנועית והבניה מחדש של קבצים (CDR)",
        "דיודות נתונים אופטיות חד-כיווניות, תיקון שגיאות FEC ובקרת זרימה",
        "הקשחת מחשבי אחזקה ניידים (PMA) וטועני נתוני משימה (MDL)",
        "ניהול מדיה נתיקה, קיוסקי סריקה ובידוד התקני USB ברחבה",
        "ניהול מפתחות הצפנה, מודולי אבטחת חומרה (HSM) ונהלי ZEROIZE",
        "אימות דו-שלבי, כרטיסים חכמים ותשתית מפתח ציבורי (PKI)",
        "חתימה קריפטוגרפית לקושחת אוויוניקה ואימות Secure Boot",
        "הפרדת VLAN, חומות אש פנימיות ומצפיני עורק תקשורת",
        "ניטור SIEM, קודי התראה SOC ושמירת יומני ביקורת חסיני-שינוי",
        "תגובה לאירוע סייבר — בידוד מקטע נגוע, איסוף זיכרון ופורנזיקה",
        "אבטחת רשתות מאמני טיסה וסימולטורים מקושרים (DIS/HLA)",
        "תשתיות אולם שרתים — מיגון EMP, הזנת UPS כפולה ומערכות קירור",
        "גיבוי קר מנותק (Offline Vault), מבחני שחזור והמשכיות תפקודית",
        "ביקורות תצורה תקופתיות, סריקת חולשות סגורה והקשחת מערכות הפעלה",
        "תחקור אירועי אבטחת מידע ודיווח חריגות הלבנה",
    ],
    "training_flighttest_governance": [
        "סמכויות אישור פעילות אווירית, מדרג פיקוד וניהול סיכונים מבצעי",
        "תכנון ובקרת ניסויי טיסה — כרטיסי ניסוי והרחבת מעטפת מדורגת",
        "טלמטריה בזמן אמת, מגבלות רעידות/עומסים וקריטריוני הפסקת ניסוי (Abort)",
        "דרישות כשירות ושמירת רמה לצוותי אוויר לפי דרגת הסמכה",
        "מינימום מזג אוויר להמראה, גישת מכשירים ונחיתה ביום ובלילה",
        "ניהול סיכוני עייפות (FRM), מגבלות יום פעילות ושעות מנוחה",
        "ניהול משאבי צוות (CRM), תדריך חירום ותקשורת תא טייס סטרילית",
        "ממשל הוראות שינוי טכניות (TD), דרגות דחיפות ומעקב יישום בצי",
        "היתרי טיסה מיוחדים (טיסת העברה / טיסת מבחן לאחר אחזקה)",
        "הפרדת תעבורה במטווחים, פרוזדורי כטב\"ם ונהלי אובדן קשר",
        "הסמכת מאמני טיסה, דרישות נאמנות סימולציה וזמני השהיית תצוגה",
        "אימוני טיסת לילה בגובה נמוך, מרווחי בטיחות קרקע ותאורת ירח",
        "ועדות חקירת תאונות ואירועי בטיחות — אבטחת זירה ושימור ראיות",
        "פריקת קופסה שחורה (FDR/CVR), קצבי דגימת ערוצים וניתוח שחזור",
        "מבקרי איכות, ביקורות כשירות תקופתיות בטייסות ואכיפת חריגים",
        "עדכון ספרות מבצעית, הפצת תיקונים ובקרת מהדורות מבוקרת",
    ],
}

APPENDIX_TITLES: list[str] = [
    "נספח א' — החרגות פעולה בתנאי קיצון, חורף והתקרחות",
    "נספח ב' — טבלאות כיול, גורמי תיקון סביבתיים ומגבלות מדבר/ים",
    "נספח ג' — מטריצת תאימות תתי-מערכות, קודי תקלות משלימים וציוד בדיקה",
    "נספח ד' — בד\"ח אימות מהיר, טופסי בקרה ורישום הנדסי מחייב",
]

# Physically coupled component tuples: (comp_name, metric_he, unit, min_val, max_val, decimals)
DOMAIN_VOCAB: dict[str, dict[str, Any]] = {
    "aviation_platforms": {
        "specs": [
            ("ממסר ראשי (`MAIN XMSN`)", "לחץ שמן מיוצב", "PSI", 44, 66, 0),
            ("תמסורת ביניים ורוטור זנב (`T/R GEARBOX`)", "טמפרטורת שמן מרבית", "°C", 96, 128, 0),
            ("סרוו היגוי ראשי דרגה א' (`#1 PRI SERVO`)", "לחץ הזנה הידראולי", "PSI", 2850, 3150, 0),
            ("סרוו היגוי ראשי דרגה ב' (`#2 PRI SERVO`)", "לחץ עבודה מיוצב", "PSI", 2820, 3140, 0),
            ("מחשב בקרת מנוע דיגיטלי (`DECU/FADEC`)", "זמן מיתוג ערוץ גיבוי", "ms", 14, 42, 0),
            ("שסתום הקזת אוויר מדחס (`BLEED VALVE`)", "סל\"ד פתיחה מדורגת NG", "%", 82.5, 93.5, 1),
            ("משאבת הגבר הידראולית גיבוי (`BACK-UP PUMP`)", "ספיקת שיא בחירום", "L/min", 18.0, 36.0, 1),
            ("מצבר הידראולי להתנעת יחידת כוח עזר (`APU ACCUMULATOR`)", "לחץ טעינה מזערי", "PSI", 2600, 3250, 0),
            ("מייצב גובה אופקי אוטומטי (`AUTO STABILATOR`)", "מהירות מעבר לזווית אפס", "K", 38, 82, 0),
            ("מערכת הגברת יציבות דו-ערוצית (`SAS-1 / SAS-2`)", "תחום תיקון חוג מהיר", "%", 8.0, 15.0, 1),
            ("מעצור רוטור הידראולי (`ROTOR BRAKE`)", "לחץ בלימה מרבי", "PSI", 155, 290, 0),
            ("נועל הגאים ורוטור בקרקע (`GUST LOCK`)", "מגבלת רוח בחניה", "K", 42, 62, 0),
            ("מערכת העברת דלק חיצונית (`ETS`)", "א-סימטריה מרבית מותרת", "lb", 320, 650, 0),
            ("וו מתלה מטען חיצוני (`CARGO HOOK`)", "זרם שחרור חשמלי", "A", 4.5, 11.5, 1),
            ("מנוף חילוץ חיצוני (`RESCUE HOIST`)", "מהירות גלילת כבל", "ft/min", 135, 245, 0),
            ("חימום כונס מנוע וחלונות (`ENG INLET ANTI-ICE`)", "טמפרטורת שפה מבוקרת", "°C", 84, 106, 0),
            ("משאבת תיחול והזנת דלק (`PRIME / FUEL BOOST`)", "לחץ הזנה לקו מנוע", "PSI", 18, 44, 0),
            ("פסי מתח חילופין `115 VAC 400Hz`", "סבולת תדר מיוצבת", "Hz", 392, 408, 0),
        ],
        "regimes": [
            "בריחוף מחוץ לאפקט קרקע (`HOGE`) במשקל גבוה",
            "בטיפוס מתמשך על מנוע יחיד (`OEI`) ביום חם מעל 35°C",
            "בגישה לנחיתה בשיפוע צד ברוח משבית מעל 20K",
            "במעבר לאוטורוטציה מטיסת שיוט בגובה בינוני",
            "בהפעלת `APU` על הקרקע כאשר הרוטור עומד",
            "בטיסה עם דלתות תא מטען פתוחות",
            "בעת א-סימטריית דלק בין בידונים חיצוניים",
            "בטיסת לילה עם `NVG` בגובה נמוך מעל שטח הררי",
        ],
        "code_fmt": "DECU-{n:03d}",
    },
    "avionics_radar_comm": {
        "specs": [
            ("מודול שידור/קליטה במערך מופע (`T/R MODULE AESA`)", "הספק שיא לערוץ", "W", 14.0, 48.0, 1),
            ("מעבד אותות מכ\"ם ספרתי (`RSP-DSP`)", "זמן עיבוד מסגרת דופלר", "ms", 4.5, 18.5, 1),
            ("מוליך גלים אטום בלחץ חנקן (`WAVEGUIDE`)", "יחס גלים עומדים מרבי", "VSWR", 1.15, 1.58, 2),
            ("יחידת קירור נוזל לאנטנה (`LIQUID COOLING UNIT`)", "טמפרטורת נוזל בכניסה", "°C", 18.0, 42.0, 1),
            ("מקלט/משדר תדר-גבוה מוצפן (`SDR TRANSCEIVER`)", "רגישות סף קליטה", "dBm", -118, -102, 0),
            ("מפתח הצפנת ערוץ וסנכרון זמן (`COMSEC/TOD`)", "שגיאת סנכרון שעון מרבית", "μs", 8, 65, 0),
            ("בקר אפיק נתונים כפול (`1553B BUS CONTROLLER`)", "זמן תגובת מסוף מרוחק", "μs", 4.0, 12.0, 1),
            ("ג'ירו לייזר טבעתי תלת-צירי (`RLG INS CORE`)", "שיעור סחיפה חופשית", "°/hr", 0.01, 0.05, 2),
            ("מקלט לווייני חסין-שיבוש (`SAASM/CRPA GPS`)", "יחס אות לרעש מזערי", "dB-Hz", 28, 44, 0),
            ("משיב זע\"ט מוצפן (`IFF MODE-5`)", "השהיית מענה חקירה", "μs", 2.5, 7.5, 1),
            ("מקלט התרעת מכ\"ם היקפי (`RWR WIDEBAND`)", "דיוק מדידת כיוון הגעה", "מעלות", 1.5, 6.0, 1),
            ("מחשב בקרת היגוי וטייס אוטומטי (`FCC-400`)", "תדר דגימת חוג בקרה", "Hz", 80, 240, 0),
            ("מייצב קו ראייה אופטי (`GIMBAL LOS`)", "רעידת קו ראייה שיורית", "μrad", 12, 55, 0),
            ("ספק כוח ממותג מוטס (`28 VDC PSU`)", "אדווה מרבית במוצא", "mV", 35, 140, 0),
        ],
        "regimes": [
            "בשידור הספק מלא במוד עקיבה מרובת-מטרות (`TWS`)",
            "בעת חסימה אלקטרונית רחבת-סרט ואובדן נעילת `GPS`",
            "במעבר אוטומטי לדממת אלחוט מבוקרת (`EMCON`)",
            "בעליית יחס גלים עומדים (`VSWR`) בקו ההזנה",
            "בטעינת מפתחות דילוג תדר וסנכרון `TOD`",
            "בהפעלה על סוללת גיבוי לאחר נפילת מחוללי `115 VAC`",
        ],
        "code_fmt": "BIT-0x{n:04X}",
    },
    "mechanical_hydraulic_maint": {
        "specs": [
            ("תמסורת פלנטרית בממסר הראשי (`PLANETARY CARRIER`)", "מרווח גב-שיניים מותר", "mm", 0.08, 0.26, 2),
            ("משאבת בוכנות הידראולית (`EDP PUMP`)", "לחץ ויסות ספיקה אפסית", "PSI", 2950, 4080, 0),
            ("מצבר הידראולי טעון חנקן (`PISTON ACCUMULATOR`)", "לחץ קדם-טעינה ב-21°C", "PSI", 1250, 2150, 0),
            ("שסתום סרוו אלקטרו-הידראולי (`EHSV`)", "זליגה פנימית מרבית במרכז", "סמ\"ק/דק'", 12, 58, 0),
            ("מסב גלילים ראשי בציר הטורבינה (`#3 BEARING`)", "חופש רדיאלי מרבי בדרג ד'", "mm", 0.03, 0.11, 2),
            ("להבי מדחס צירי שלבים 1-5 (`COMPRESSOR BLADES`)", "עומק שריטה מרבי בשפה", "mm", 0.15, 0.65, 2),
            ("משכך הידרו-פנאומטי בכן נסע (`OLEO STRUT`)", "גובה חשיפת כרום תחת משקל", "mm", 75, 165, 0),
            ("קליפר ודיסק מעצור הרוטור (`ROTOR BRAKE`)", "עובי רפידת חיכוך מזערי", "mm", 3.2, 6.4, 1),
            ("מוט היגוי ומיסב קצה (`PITCH LINK ROD END`)", "מומנט הידוק אום נעילה", "N·m", 42, 118, 0),
            ("מסנן שמן חוזר (`RETURN FILTER`)", "הפרש לחץ לפתיחת חיווי", "PSI", 55, 95, 0),
            ("שסתום פורק לחץ ראשי (`RELIEF VALVE`)", "לחץ פריצה מלא על מבדק", "PSI", 3350, 4550, 0),
            ("תוף כבל ומצמד החלקה במנוף (`HOIST CLUTCH`)", "עומס החלקה מכויל", "lb", 1250, 1850, 0),
        ],
        "regimes": [
            "בביקורת תקופתית לאחר 300 שעות בסביבה מדברית",
            "בבדיקת אטימות בלחץ סטטי מרבי על מתקן הרצה",
            "בסריקת אל-הרס אולטרסונית (`NDT`) לשורש הלהב",
            "לאחר נחיתה כבדה או חריגת מומנט פיתול רגעית",
            "בעלייה בריכוז מתכות שחיקה בבדיקת `SOAP`",
            "בהידוק מדורג בצלב ואימות מומנט סגירה רטוב",
        ],
        "code_fmt": "MNT-{n:03d}",
    },
    "ground_safety_hazmat_fire": {
        "specs": [
            ("מערכת הצפת גז `Novec-1230` בהאנגר", "ריכוז תכנוני בנפח האולם", "% נפחי", 4.5, 6.2, 1),
            ("גלאי להבה אופטי משולב `UV/IR`", "זמן אימות להבה לפני אזעקה", "שניות", 1.5, 4.5, 1),
            ("בקבוק כיבוי אש תא מנוע (`HALON BOTTLE`)", "לחץ חנקן תקין ב-21°C", "PSI", 575, 650, 0),
            ("תותח קצף `AFFF` ברכב כבאות (`ARFF`)", "לחץ עבודה בנחיר ההספקה", "bar", 11.5, 16.5, 1),
            ("גלאי אדי הידרזין נייד (`H-70 DETECTOR`)", "סף אזעקה נשימתית מיידית", "ppm", 0.10, 0.50, 2),
            ("עגלת מילוי חמצן נוזלי (`LOX CART`)", "לחץ שסתום ביטחון ראשי", "PSI", 65, 110, 0),
            ("מערך הארקת תדלוק חם (`FARP GROUNDING`)", "התנגדות מרבית לאלקטרודה", "Ω", 2.0, 9.5, 1),
            ("תא בידוד למצברי ליתיום (`LI-ION DRUM`)", "טמפרטורת הפעלת קירור מים", "°C", 68, 86, 0),
            ("מכשיר ניטור רב-גזי לחלל מוקף (`LEL METER`)", "סף גבול נפיצות מרבי לכניסה", "% LEL", 2.0, 8.0, 1),
            ("מוט גרירה ופין גזירה (`TOWBAR SHEAR PIN`)", "מהירות גרירה מרבית ברחבה", "km/h", 6.0, 12.0, 1),
            ("אזור הרחקת קרינת מכ\"ם (`HERP CONE`)", "רדיוס בטיחות בחזית חרטום", "m", 15.0, 42.0, 1),
            ("יניקת אבק סיבי פחמן (`HEPA EXTRACTOR`)", "ספיקת שאיבה מזערית בשולחן", "m³/hr", 420, 980, 0),
        ],
        "regimes": [
            "בעת תדלוק חם (`FARP`) בלילה כשהמנועים בסרק",
            "באזעקת אש מאומתת משני גלאי להבה באולם האחזקה",
            "בדליפת אדי הידרזין `H-70` מיחידת כוח חירום",
            "בכניסת עובד למכל דלק פנימי לצורך איטום מבני",
            "במילוי חמצן נוזלי `LOX` ברחבת הבטון",
            "באירוע חילוץ מתא טייס אפוף עשן חומרים מרוכבים",
        ],
        "code_fmt": "SAF-{n:03d}",
    },
    "aviation_medicine_sar": {
        "specs": [
            ("מחולל חמצן מוטס (`OBOGS`)", "לחץ חלקי מינימלי במסכה", "mmHg", 145, 225, 0),
            ("ממיר חמצן נוזלי (`LOX CONVERTER`)", "לחץ עבודה בקו ההזנה", "PSI", 70, 95, 0),
            ("וסת חליפת אנטי-G (`ANTI-G VALVE`)", "שיעור ניפוח לכל יחידת G", "PSI/G", 1.2, 1.8, 1),
            ("תא לחץ היפרברי (`HYPERBARIC CHAMBER`)", "עומק טיפול שווה-ערך מרבי", "רגל מי-ים", 60, 165, 0),
            ("מנשם טיפול נמרץ מוטס (`VENTILATOR`)", "נפח גאות מבוקר בפיצוי גובה", "mL", 380, 620, 0),
            ("מוניטור-דפיברילטור מוטס (`DEFIBRILLATOR`)", "זרם דליפה מרבי למטופל", "μA", 25, 80, 0),
            ("משאבת עירוי נפחית (`INFUSION PUMP`)", "קצב הזלפה מיוצב בטיפוס", "mL/hr", 30, 240, 0),
            ("סל חילוץ ימי ורתמה (`RESCUE BASKET`)", "עומס עבודה בטוח להרמה", "lb", 450, 620, 0),
            ("משקפי ראיית לילה (`GEN-3 NVG`)", "חדות ראייה מזערית בבדיקה", "מחזורים/מ\"ר", 1.1, 1.6, 2),
            ("בלון חמצן חירום אישי (`BAILOUT O2`)", "משך אספקה בצלילת חירום", "דקות", 10, 22, 0),
            ("שמיכת חימום אקטיבית (`THERMAL BLANKET`)", "טמפרטורת יעד מבוקרת", "°C", 38.0, 42.0, 1),
        ],
        "regimes": [
            "באובדן דיחוס מהיר בתא מעל גובה 25,000 רגל",
            "בפינוי מוטס של נפגע מונשם במהלך טיפוס לשיוט",
            "בחילוץ ימי במנוף במצב ים 4 ומים מתחת ל-14°C",
            "בפינוי נפגע מכת חום מהמדבר בטמפרטורת תא גבוהה",
            "בהופעת תסמיני דקומפרסיה (`DCS`) לאחר גיחת רום",
            "בטיסת לילה ממושכת עם `NVG` בתאורת ירח נמוכה",
        ],
        "code_fmt": "MED-{n:03d}",
    },
    "logistics_supply_munitions": {
        "specs": [
            ("בונקר תחמושת מבוקר (`IGLOO MAGAZINE`)", "לחות יחסית מרבית מותרת", "% RH", 45, 65, 0),
            ("מארז נורי הטעיה ומוץ (`FLARE CANISTER`)", "אורך חיי מדף באריזה אטומה", "חודשים", 36, 72, 0),
            ("רכיב פירוטכני (`CAD/PAD CARTRIDGE`)", "טמפרטורת אחסון מרבית", "°C", 24, 35, 0),
            ("מקרר שרשרת קירור לדבקים (`PRE-PREG FREEZER`)", "תחום הקפאה רציף", "°C", -24, -15, 0),
            ("שקית מחסום לחות (`ESD MBB BAG`)", "סף לחות פנימית להשבתה", "% RH", 10, 20, 0),
            ("משטח הטסה מאלומיניום (`463L PALLET`)", "משקל מטען נטו מרבי", "lb", 7500, 10000, 0),
            ("שרשרת עיגון ומותחן (`TIE-DOWN CHAIN`)", "כושר ריסון נקוב לשרשרת", "lb", 10000, 25000, 0),
            ("רצועת תלייה למטען חוץ (`CARGO SLING`)", "עומס עבודה מותר WLL", "lb", 6000, 18000, 0),
            ("מכל שימור מנוע בחנקן (`ENGINE CONTAINER`)", "לחץ חנקן יבש חיובי", "PSI", 4.0, 8.5, 1),
            ("גליל גז דחוס לתעופה (`N2/O2 CYLINDER`)", "מרווח בדיקה הידרוסטטית", "חודשים", 36, 60, 0),
            ("אטמי אלסטומר `Viton`", "תוספת הארכת תוקף בבדיקה", "חודשים", 12, 36, 0),
        ],
        "regimes": [
            "באחסון ארוך-טווח מעל 24 חודשים במחסן מבוקר לחות",
            "בחריגת טמפרטורה מצטברת במכל שרשרת קירור בשינוע",
            "בהעמסת מטען א-סימטרי כבד על משטח `463L`",
            "באחסון פירוטכניקה בקבוצות תאימות שונות במתחם",
            "בהנפקת חירום `AOG` הכוללת קניבליזציה מבוקרת",
            "בבדיקת הארכת חיי מדף לאצוות נורים ואטמים",
        ],
        "code_fmt": "LOG-{n:03d}",
    },
    "it_cyber_airgap": {
        "specs": [
            ("דיודת נתונים אופטית (`OPTICAL DATA DIODE`)", "תפוקת העברה חד-כיוונית", "Mbps", 420, 960, 0),
            ("אשכול הלבנת קבצים (`CDR CLUSTER`)", "זמן עיבוד מרבי לקובץ", "שניות", 12, 95, 0),
            ("מודול הצפנה חומרתי (`FIPS HSM`)", "זמן מחיקת מפתחות בטמפר", "ms", 40, 220, 0),
            ("מחשב אחזקה נייד לקו טיסה (`PMA`)", "זמן נעילת מסך אוטומטית", "שניות", 120, 480, 0),
            ("טוען נתוני משימה (`MDL LOADER`)", "קצב אימות חתימת SHA-384", "MB/s", 65, 240, 0),
            ("קיוסק הסגר למדיה נתיקה (`USB KIOSK`)", "משך סריקה ב-4 מנועים", "שניות", 90, 420, 0),
            ("מצפין עורק תקשורת (`L2 ENCRYPTOR`)", "השהיית הצפנה מקצה לקצה", "μs", 45, 280, 0),
            ("ליבת איסוף יומני ביקורת (`AIR-GAP SIEM`)", "תקופת שמירה בארכיון WORM", "ימים", 180, 730, 0),
            ("מארז שרתים ממוגן (`EMP ENCLOSURE`)", "ניחות שדה אלקטרומגנטי", "dB", 80, 110, 0),
            ("מערכת אל-פסק כפולה (`ONLINE UPS`)", "זמן גיבוי בעומס נקוב", "דקות", 60, 180, 0),
            ("מסנן פרוטוקולי סימולציה (`DIS/HLA GUARD`)", "גודל מסגרת מרבי מורשה", "Bytes", 1024, 1460, 0),
        ],
        "regimes": [
            "בהעברת חבילת עדכון קושחה חתומה אל הרשת המבודדת",
            "בזיהוי חריגת חתימה או קובץ מקונן בעמדת ההלבנה",
            "בעומס שיא על ערוץ ה-`UDP` של הדיודה האופטית",
            "באירוע חשד לחיבור מדיה לא-מולבנת למחשב `PMA`",
            "בהפעלת נוהל איפוס מפתחות חירום (`ZEROIZE`)",
            "במעבר אולם השרתים הממוגן להזנת `UPS` חירום",
        ],
        "code_fmt": "SEC-{n:04d}",
    },
    "training_flighttest_governance": {
        "specs": [
            ("תחנת טלמטריה לניסויי טיסה (`FT TELEMETRY`)", "אובדן מנות מרבי לפני הפסקה", "ms", 150, 650, 0),
            ("מקליט נתוני טיסה וקול (`FDR / CVR`)", "משך הקלטת שמע רציפה בתא", "דקות", 120, 240, 0),
            ("מאמן טיסה מלא (`LEVEL-D SIMULATOR`)", "השהיית תגובה חזותית מרבית", "ms", 90, 150, 0),
            ("מערכת ניטור נתוני טיסה (`FOQA / HUMS`)", "פרק זמן מרבי לפריקת גיחה", "שעות", 4, 24, 0),
            ("בקרת בטיחות מטווח (`RANGE CONTROL`)", "מרווח הפרדה אנכי מפרוזדור", "רגל", 1500, 4000, 0),
            ("ועדת הוראות שינוי טכניות (`TD BOARD`)", "חלון יישום להוראה דחופה", "שעות טיסה", 5, 25, 0),
            ("מערכת מעקב כשירות צוותים (`CURRENCY REG`)", "תקופת שמירת כשירות לילה", "ימים", 21, 60, 0),
            ("מטריצת ניהול עייפות (`FRM MATRIX`)", "מנוחת צוות מזערית בין יממות", "שעות", 10.0, 14.0, 1),
            ("משואת איתור תת-ימית (`ULB 37.5 kHz`)", "משך שידור רציף בסוללה", "ימים", 30, 90, 0),
            ("מד ראות מסלול (`RVR SENSOR`)", "טווח ראות מזערי להמראת אימון", "m", 400, 1200, 0),
        ],
        "regimes": [
            "בגיחת ניסוי להרחבת מעטפת מהירות ועומסי מבנה",
            "באובדן ערוץ טלמטריה ראשי מעבר לחלון ההשהיה",
            "בהזנקת צוות לאחר הפסקת פעילות מתחת למינימום מז\"א",
            "בגיחת אימון לילה בגובה נמוך עם משקפי `NVG`",
            "לאחר פרסום הוראת שינוי טכנית (`TD`) דחופה בצי",
            "בפריקת קופסה שחורה (`FDR/CVR`) לאחר אירוע בטיחות",
        ],
        "code_fmt": "GOV-{n:03d}",
    },
}

POLYSEMOUS_FAMILIES: list[dict[str, Any]] = [
    {
        "term_he": "מצבר",
        "contexts": [
            ("מצבר חשמלי ראשי בתא המטוס (`MAIN ELECTRICAL BATTERY`)", "מתח עבודה מינימלי להתנעה ללא מקור חוץ", "VDC", 22.4, 27.6, 1),
            ("מצבר הידראולי להתנעת יחידת כוח עזר (`APU HYDRAULIC ACCUMULATOR`)", "לחץ טעינה מינימלי לפני פתיחת שסתום התנעה", "PSI", 2450, 3450, 0),
            ("מצבר הידראולי חירום למעצורי גלגלים (`EMERGENCY BRAKE ACCUMULATOR`)", "לחץ שמור ל-6 לחיצות בלימה מלאות", "PSI", 1650, 2380, 0),
            ("מצבר גיבוי אל-פסק באולם שרתים/קרון שליטה (`UPS BATTERY BANK`)", "זמן החזקת עומס מלא בניתוק רשת החשמל", "דקות", 45, 210, 0),
        ],
    },
    {
        "term_he": "לחץ עבודה",
        "contexts": [
            ("לחץ עבודה במערכת ההידראולית הראשית (`PRIMARY HYDRAULIC SYSTEM`)", "תחום פעולה מיוצב בעומס מלא", "PSI", 2550, 4950, 0),
            ("לחץ עבודה בתדלוק בלחץ חד-נקודתי (`SINGLE-POINT PRESSURE REFUEL`)", "לחץ מרבי מותר בחיבור הפייה לכנף/גוף", "PSI", 38, 58, 0),
            ("לחץ עבודה במערכת אוויר פנאומטית / הקזת מדחס (`PNEUMATIC BLEED`)", "לחץ מווסת בקו הפשרת קרח וחימום", "PSI", 42, 118, 0),
            ("לחץ עבודה ביציאת וסת חמצן לצוות/מנשם (`OXYGEN REGULATOR DELIVERY`)", "לחץ הזנה תקני למסכת צוות או מנשם מוטס", "PSI", 64, 92, 0),
            ("לחץ עבודה בבקבוק כיבוי אש טעון חנקן (`FIRE EXTINGUISHER BOTTLE`)", "לחץ תקין במדידה בטמפרטורת סביבה 21°C", "PSI", 540, 860, 0),
        ],
    },
    {
        "term_he": "מעצור",
        "contexts": [
            ("מעצור רוטור הידראולי (`ROTOR BRAKE`)", "לחץ הידראולי מרבי בעצירת להבים מתחת ל-40% NR", "PSI", 145, 340, 0),
            ("מעצור גלגלים ראשי / מעצור חניה (`WHEEL PARKING BRAKE`)", "טמפרטורת דיסק מרבית מותרת לפני המראה חוזרת", "°C", 210, 430, 0),
            ("מעצור הגאים ונועל רוח על הקרקע (`GUST LOCK`)", "מגבלת מהירות רוח מרבית בחניה עם נועל משולב", "K", 42, 68, 0),
            ("מעצור תוף כבל במנוף חילוץ/הרמה (`HOIST DRUM BRAKE`)", "עומס החזקה סטטי מזערי ללא החלקת כבל", "lb", 1450, 3200, 0),
        ],
    },
    {
        "term_he": "זמן השהייה",
        "contexts": [
            ("זמן השהייה לצינון מתנע בין מחזורי התנעה (`STARTER COOLDOWN`)", "המתנה מחייבת בין ניסיון התנעה שני לשלישי", "שניות", 60, 240, 0),
            ("זמן השהייה לפני פליטת גז כיבוי אש באולם תחזוקה (`FIRE DISCHARGE DELAY`)", "חלון פינוי צוות מהישמע צופר אזעקה מצטלבת", "שניות", 20, 45, 0),
            ("זמן השהייה לניתוק סשן אוטומטי במסוף מסווג (`IDLE SESSION TIMEOUT`)", "נעילת מסוף וניתוק אסימון חכם בהיעדר קלט", "שניות", 120, 600, 0),
            ("זמן השהייה על הקרקע לפני טיסה לאחר טיפול בתא לחץ (`POST-HYPERBARIC WAIT`)", "איסור חשיפה לדיחוס מופחת לאחר טבלת טיפול", "שעות", 18, 48, 0),
        ],
    },
    {
        "term_he": "טמפרטורת סף",
        "contexts": [
            ("טמפרטורת סף גזי פליטה להתראת מנוע (`TGT / ITT WARNING THRESHOLD`)", "סף הפעלת חיווי כתום/אדום במאמץ מרבי", "°C", 825, 965, 0),
            ("טמפרטורת סף שמן ממסר ראשי (`MAIN GEARBOX OIL LIMIT`)", "גבול עליון לפעולה ממושכת לפני הפחתת כוח", "°C", 104, 138, 0),
            ("טמפרטורת סף עליונה בשרשרת קירור לדבקים ואטמים (`COLD-CHAIN LIMIT`)", "חריגה המחייבת פסילת אצווה או בדיקת מעבדה", "°C", -12, 8, 0),
            ("טמפרטורת סף לגילוי בריחה תרמית במארז מצבר/שרתים (`THERMAL CUTOFF`)", "סף ניתוק מגען ראשי והפעלת אוורור חירום", "°C", 66, 89, 0),
        ],
    },
    {
        "term_he": "מרווח ביקורת",
        "contexts": [
            ("מרווח ביקורת בורוסקופ לחטיבה חמה במנוע (`HOT-SECTION BORESCOPE`)", "תדירות בדיקה מחייבת בשעות מנוע מצטברות", "שעות מנוע", 125, 450, 0),
            ("מרווח ביקורת אל-הרס לשורש להב ושלדה (`NDT STRUCTURAL INTERVAL`)", "סריקת אולטרסאונד/זרמי ערבולת בדרג ב'", "שעות טיסה", 200, 750, 0),
            ("מרווח ביקורת איכות דס\"ל ומפרידי מים במאגר (`FUEL QUALITY SAMPLING`)", "דיגום מוליכות, מים חופשיים וזיהום מיקרוביאלי", "ימים", 7, 45, 0),
            ("מרווח ביקורת שלמות חתימות קושחה ויומני SIEM (`CYBER AUDIT CYCLE`)", "אימות גיבוב קריפטוגרפי בעמדות קצה ומלבינים", "ימים", 14, 90, 0),
        ],
    },
    {
        "term_he": "סף זליגה",
        "contexts": [
            ("סף זליגה הידראולית חיצונית מבוכנת סרוו (`ACTUATOR WEEP LIMIT`)", "קצב טיפות מרבי מותר בדקה לפני פסילת אטם", "טיפות/דקה", 1, 6, 0),
            ("סף זליגה של זרם חשמלי במכשור רפואי מוטס (`PATIENT LEAKAGE CURRENT`)", "גבול עליון בבדיקת בטיחות לפני רישוי הטסה", "μA", 35, 95, 0),
            ("סף זליגה של אדי חומ\"ס/הידרזין באזור עבודה (`VAPOR ALARM SETPOINT`)", "ריכוז באוויר המפעיל אזעקת פינוי מיידית", "ppm", 0.05, 1.8, 2),
            ("סף זליגה אלקטרומגנטית ממארז ממוגן (`EMP/TEMPEST ATTENUATION`)", "ניחות מינימלי נדרש בתדר בדיקה 10 GHz", "dB", 72, 108, 0),
        ],
    },
    {
        "term_he": "עומס מרבי",
        "contexts": [
            ("עומס מרבי להמראה של כלי הטיס (`MAXIMUM TAKEOFF WEIGHT`)", "מגבלת משקל כולל בתנאי אטמוספרה תקנית", "lb", 3750, 164000, 0),
            ("עומס מרבי על וו מתלה מטען חיצוני (`EXTERNAL CARGO HOOK LIMIT`)", "כושר נשיאה מבני מורשה על המתלה המרכזי", "lb", 2000, 36000, 0),
            ("עומס מרבי על כבל מנוף החילוץ (`RESCUE HOIST RATED LOAD`)", "משקל הרמה מרבי מותר במהירות גלילה תקנית", "lb", 550, 680, 0),
            ("עומס מרבי ליחידת שטח על משטח הטסה 463L (`FLOOR LOADING LIMIT`)", "לחץ רצפה מרבי מותר ללא פלטות פיזור עומס", "lb/sq.ft", 220, 480, 0),
        ],
    },
    {
        "term_he": "זמן תגובה",
        "contexts": [
            ("זמן תגובה של מפעיל סרוו היגוי לפקודת מדרגה (`SERVO STEP RESPONSE`)", "זמן הגעה ל-90% ממהלך הבוכנה בעומס תקני", "ms", 28, 95, 0),
            ("זמן תגובה של מערכת גילוי והצפת אש בתא מנוע (`FIRE DETECTION LOOP`)", "מזמן חציית סף החום ועד הידלקות נורית `FIRE`", "שניות", 1.2, 4.8, 1),
            ("זמן תגובה של צוות כבאות והצלה לקצה מסלול (`ARFF RESPONSE SLA`)", "הגעת רכב ראשון והפעלת תותח קצף בכוננות", "דקות", 1.5, 3.5, 1),
            ("זמן תגובה לבידוד אוטומטי של מקטע רשת נגוע (`SOC AUTO-CONTAINMENT`)", "מזיהוי חתימת תקיפה קריטית ועד חסימת `VLAN`", "שניות", 4, 25, 0),
        ],
    },
    {
        "term_he": "מתח סף",
        "contexts": [
            ("מתח סף תחתון להתראת התרוקנות מצבר חירום (`LOW BATT BUS CAUTION`)", "סף הדלקת אזהרה לפני אובדן פס חיוני", "VDC", 21.2, 23.8, 1),
            ("מתח סף תקין באפיק זרם חילופין תלת-פאזי (`115 VAC 400Hz BUS`)", "גבול תחתון לניתוק אוטומטי של ממסר גנרטור", "VAC", 104.0, 109.5, 1),
            ("מתח סף לבדיקת פריצת בידוד בצמות מתח גבוה (`HIPOT DIELECTRIC TEST`)", "מתח בדיקה מבוקר למשך 60 שניות ללא פריצה", "V", 1250, 2750, 0),
            ("מתח סף הפעלה למגביל נחשולי ברק בכניסת אנטנה (`TRANSIENT CLAMP`)", "מתח הידוק מרבי להגנת מקלט ה-RF", "V", 36, 94, 0),
        ],
    },
]

# Domain-aligned Tier-2 Cross-Language Synonym Bank (4 per domain = 32 distinct acronym <-> everyday Hebrew bridges)
CROSS_LANG_BY_DOMAIN: dict[str, list[tuple[str, str, str, str, float, float, int]]] = {
    "aviation_platforms": [
        ("FADEC", "Dual-Channel Switchover Latency", "זמן מיתוג מרבי מערוץ בקרה ראשי לערוץ משני במחשב בקרת המנוע", "ms", 12, 46, 0),
        ("BLEED", "Compressor Bleed Shutoff OAT", "טמפרטורת אוויר חיצונית מעליה נסגר אוטומטית שסתום הקזת אוויר מדחס", "°C", 39, 49, 0),
        ("GUST LOCK", "Max Parked Wind Engagement", "מגבלת רוח מרבית לחניית כלי טיס עם נועל הגאים ורוטור משולב", "K", 46, 66, 0),
        ("ETS", "External Tank Max Fuel Asymmetry", "הפרש דלק מרבי מותר בין בידונים חיצוניים לפני הפסקת העברה", "lb", 340, 620, 0),
    ],
    "avionics_radar_comm": [
        ("VSWR", "Max Antenna Feed VSWR", "יחס גלים עומדים מרבי מותר בקו ההזנה לאנטנה לפני הפחתת הספק שידור", ":1", 1.32, 1.88, 2),
        ("BITE", "Startup Self-Test Timeout", "משך מרבי להשלמת בדיקה עצמית מובנית בעליית מתח למכלול האוויוני", "שניות", 14, 58, 0),
        ("MTBF", "Certified Operational Reliability", "זמן ממוצע מובטח בין תקלות במכלול בתנאי הפעלה מוטסים", "שעות", 1400, 6200, 0),
        ("EMCON", "RF Silence Residual Leakage Floor", "סף פליטת שידור שיורית מרבית מותרת במצב דממת אלחוט מלאה", "dBm", -95, -68, 0),
    ],
    "mechanical_hydraulic_maint": [
        ("SOAP", "Fe Wear Metal Reject Threshold", "סף ריכוז מתכת ברזל בדגימת שמן המחייב קרקוע מיידי של הממסר או המנוע", "ppm", 38, 96, 0),
        ("NDT", "Min Detectable Crack Length", "אורך סדק מזערי הניתן לגילוי מובטח בסריקת אל-הרס מכוילת", "mm", 0.45, 1.85, 2),
        ("EHSV", "Null-Bias Internal Leakage Max", "זליגה הידראולית פנימית מרבית מותרת בשסתום הסרוו במצב ניטרלי", "mL/min", 14, 54, 0),
        ("TBO", "Depot Overhaul Interval", "מרווח שעות פעולה מרבי בין שני שיפוצים כלליים בדרג ד'", "שעות", 1200, 3600, 0),
    ],
    "ground_safety_hazmat_fire": [
        ("FARP", "Min Rotor-to-Nozzle Standoff", "מרחק בטיחות מזערי בין קצה להב לפתח תדלוק בנקודת תדלוק חם בשטח", "m", 14.5, 29.0, 1),
        ("TLV-TWA", "8-Hour Shift Vapor Exposure Limit", "סף חשיפה ממוצע משוקלל למשמרת 8 שעות לאדי חומר מסוכן", "ppm", 0.08, 12.5, 2),
        ("IDLH", "Immediate Evacuation Concentration", "ריכוז מסכן חיים באופן מיידי המחייב נטישת אזור עם מנ\"פ", "ppm", 15, 180, 0),
        ("HERP", "Personnel RF Safe Standoff", "מרחק בטיחות מזערי לצוות קרקע מול אנטנה משדרת למניעת פגיעת קרינה", "m", 11.0, 48.0, 1),
    ],
    "aviation_medicine_sar": [
        ("OBOGS", "O2 Purity @ FL250", "ריכוז חמצן מינימלי ממחולל חמצן מוטס בגובה 25,000 רגל", "%", 88.5, 95.8, 1),
        ("TUC", "Time of Useful Consciousness @ FL320", "זמן תודעה מועילה של איש צוות ללא אספקת חמצן בגובה 32,000 רגל", "שניות", 28, 56, 0),
        ("LOX", "Converter Relief Valve Crack Pressure", "לחץ פתיחת שסתום פריקה בממיר חמצן נוזלי למניעת לחץ-יתר", "PSI", 95, 142, 0),
        ("NVG", "Min Lunar Illumination Floor", "סף תאורת ירח מינימלי מותר לטיסת אימון נמוכה עם משקפי ראיית לילה", "%", 18, 35, 0),
    ],
    "logistics_supply_munitions": [
        ("AOG", "Critical Dispatch SLA", "זמן מרבי לניפוק ואספקת חלף קריטי לכלי טיס מושבת על הקרקע", "שעות", 2.5, 8.0, 1),
        ("NEW", "Max Bunker Cell Net Explosive Weight", "משקל חומר נפץ נטו מרבי מותר בתא אחסון בודד בבונקר", "kg", 1250, 6800, 0),
        ("ESD", "Wrist-Strap Grounding Resistance", "התנגדות הארקה תקינה של רצועת פרק יד בעמדת עבודה לאלקטרוניקה", "MΩ", 0.85, 4.50, 2),
        ("WLL", "Sling Working Load Limit", "עומס עבודה בטוח מרבי לרצועת תלייה לפני החלת מקדם הבטיחות", "lb", 4500, 16500, 0),
    ],
    "it_cyber_airgap": [
        ("ZEROIZE", "Crypto Key Wipe Duration", "משך מחיקת חירום מוחלטת של מפתחות הצפנה מזיכרון המערכת", "ms", 85, 420, 0),
        ("CDR", "Max Sanitization File Size", "גודל קובץ מרבי מותר להלבנה והבניה מחדש במעבר לרשת המבודדת", "MB", 180, 850, 0),
        ("MTU", "Encrypted Tunnel Frame MTU", "גודל חבילת תקשורת מרבי ללא פיצול בעורק המוצפן", "Bytes", 1360, 1472, 0),
        ("FEC", "Optical Diode Redundancy Overhead", "שיעור יתירות תיקון שגיאות קדמי בערוץ הדיודה החד-כיוונית", "%", 12.5, 28.0, 1),
    ],
    "training_flighttest_governance": [
        ("RVR", "CAT-II Approach Min RVR", "טווח ראות מסלול מינימלי מותר לגישת מכשירים ונחיתה בתנאי ערפל", "m", 320, 750, 0),
        ("FDR", "Crash-Protected Memory Retention", "משך עמידות תא הזיכרון של הקופסה השחורה בחום שריפה 1,100°C", "דקות", 35, 65, 0),
        ("FRM", "Min Circadian Rest Window", "חלון מנוחה מזערי מחייב לצוות אוויר לאחר גיחת לילה חוצת חצות", "שעות", 10.5, 14.5, 1),
        ("TD", "Urgent Fleet Compliance Deadline", "סד זמנים מרבי בשעות טיסה להשלמת הוראת שינוי טכנית דחופה בצי", "שעות טיסה", 6, 20, 0),
    ],
}

# 44 Inter-document cross-references: 26 dev->dev and 18 holdout->holdout (zero cross-split contamination).
INTER_DOC_LINKS_SPEC: list[tuple[int, int, str, str, str, str, str, str]] = [
    # --- 26 DEV -> DEV INTER-DOCUMENT LINKS ---
    (1, 83, "dev", "override", "לחץ מינימלי במצבר APU להתנעה בטמפרטורה מתחת ל-5°C", "2,850 PSI", "3,120 PSI", "עדכון מגבלות התנעה חורף 2025 בהוראת TD-2025-14"),
    (2, 83, "dev", "override", "סף NR מרבי למשיכת מעצור רוטור בחירום קרקע עם שני מנועים כבויים", "76% NR", "68% NR", "הפחתת עומס תרמי על דיסק הבלימה לפי TD-2025-14"),
    (5, 83, "dev", "override", "זמן השהייה מזערי לצינון מתנע בין שני ניסיונות התנעה רצופים בשרף-ד'", "60 שנ'", "85 שנ'", "הוראת עדכון טכנית TD-2025-14 למנועי 701D/CC"),
    (3, 4, "dev", "override", "מהירות אווירית מרבית של יסעור-2025 עם מטען חיצוני כפול מעל 24,000 lb", "125K", "104K", "הוראת הטסת מטען חיצוני כבד ותדלוק אווירי"),
    (10, 11, "dev", "override", "מגבלת רוח צד מרבית לנחיתת איתן-רום על מסלול רטוב או בתנאי התקרחות קלה", "18K", "12.5K", "תוספת הפעלה בתנאי התקרחות ורוחות גזירה"),
    (1, 38, "dev", "join", "עובי מינימלי לפסילת רפידות חיכוך בקליפר מעצור הרוטור של ינשוף-מ'", "לחץ PARK 480-620 PSI", "3.40 mm", "הוראת אחזקה לקליפר ורפידות מעצור רוטור"),
    (3, 31, "dev", "join", "מומנט הידוק סופי לאום ההידוק הראשי של תמסורת הממסר הראשי בדרג ד'", "פיתול ממושך 100%", "1,480 N·m", "ספר שיפוץ ממסר ראשי ותמסורת זנב"),
    (5, 33, "dev", "join", "אורך סדק תרמי מרבי מותר בלהב טורבינה שלב 1 בבדיקת בורוסקופ למנוע 701D", "TGT מרבי 961°C", "1.15 mm", "ספר בדיקות בורוסקופ וחטיבה חמה T700/701D"),
    (7, 58, "dev", "join", "זמן שהייה מרבי של מחלץ במים בטמפרטורה 12°C לפני העלאה במנוף עטלף-ים", "עומס מנוף 600 lb", "22 דקות", "נוהל חילוץ ימי מוטס וטיפול בהיפותרמיה"),
    (8, 36, "dev", "join", "סף ריכוז חלקיקי כסף (Ag) בשמן מנוע המחייב בדיקת מסבים מיידית בלהטוט-7", "לחץ שמן מנוע 1,450 PSI", "14 ppm", "מדריך ניתוח ספקטרומטרי לשמנים SOAP"),
    (9, 69, "dev", "join", "מקדם ריסון קדמי מחייב בשרשראות MB-1 להטסת משטח 463L בשמשון-ג'", "משקל המראה 164,000 lb", "8.0G קדימה / 4.5G מעלה", "נוהל ריסון מטענים אוויריים ומשטחי 463L"),
    (19, 25, "dev", "join", "קוד תקלת BITE במחשב FCC-400 בעת אובדן סנכרון ייצוב אנטנה מול מכ\"ם אופק-7", "תדר שידור X-Band", "BIT-0x4C18", "אוגדן קודי BITE למחשב בקרת טיסה FCC-400"),
    (20, 24, "dev", "override", "רוחב חריץ זמן (Time-Slot Guard) בעורק שלהבת-Link במוד דילוג מהיר", "1.80 ms", "1.25 ms", "הוראת הקצאת תדרים ועורק נתונים שלהבת-Link"),
    (21, 82, "dev", "join", "תדירות החלפת מפתח הצפנה יומי למשיב זע\"ט מגן-5 מתא HSM מבצעי", "Mode-5 Level-2", "כל 24 שעות (חפיפה 30 דק')", "נוהל ניהול מפתחות HSM ואיפוס ZEROIZE"),
    (23, 73, "dev", "override", "הארכת חיי מדף מרבית לאצוות נורי הטעיה אינפרא-אדום לאחר ניסוי בעירה מדגמי", "36 חודשים", "54 חודשים (תוספת 18 חודשים)", "הוראת בדיקת אצוות והארכת חיי מדף לנורים ומוץ"),
    (32, 37, "dev", "join", "מומנט סגירה רטוב למחבר לחץ AN-12 בקו סרוו הידראולי 3000 PSI", "לחץ מערכת 3,000 PSI", "92 N·m (815 lb-in)", "טבלאות אב למומנטי סגירה ומחברים תעופתיים"),
    (34, 35, "dev", "join", "תדר מתמר אולטרסוני לבדיקת סדקים בצילינדר משכך כן הנסע הראשי", "לחץ חנקן במשכך", "5.0 MHz בזווית 45°", "ספר בדיקות אל-הרס NDT לשלדה ורוטורים"),
    (44, 48, "dev", "override", "טווח הרחקת צוות קרקע (HERP) בחזית אנטנת מכ\"ם פעילה ברחבת החניה", "18.0 מטרים", "26.5 מטרים", "נוהל מניעת FOD וטווחי בטיחות קרינת מכ\"ם ולייזר"),
    (45, 49, "dev", "join", "נפח מים מינימלי לקירור והשקעת תא מצבר ליתיום תעופתי בבריחה תרמית בהאנגר", "הצפת Novec-1230", "190 ליטר במכל בידוד", "הוראת חירום לבריחה תרמית במצברי ליתיום"),
    (47, 46, "dev", "join", "רדיוס פינוי מיידי במורד הרוח בעת דליפת הידרזין H-70 בסמוך לנקודת FARP", "מרחק תדלוק 22 מ'", "250 מטרים ביום / 400 מטרים בלילה", "נוהל חירום לדליפת הידרזין H-70"),
    (56, 50, "dev", "join", "מרחק הפרדה מזערי בין עגלת מילוי חמצן נוזלי LOX למקור אספלט/שמן ברחבה", "לחץ מערכת OBOGS/LOX", "15.5 מטרים על משטח בטון בלבד", "בד\"ח בטיחות לעגלות חמצן LOX ברחבה"),
    (57, 62, "dev", "override", "ספיקת חמצן מרבית למטופל יחיד בקטגוריית טריאז' T2 בעת קיצוב חמצן באר\"ן מוטס", "6.0 L/min", "3.5 L/min (יעד SpO2 ≥ 92%)", "כרטיס טריאז' מוטס ומאזן חמצן באירוע רב-נפגעים"),
    (59, 61, "dev", "join", "תקופת השבתת טיסה מחייבת לאחר נטילת תרופת אנטיהיסטמין דור-שני או משכך כאב נרקוטי", "כשירות טיסת NVG", "48 שעות (אנטיהיסטמין מאושר: 24 שעות לאחר מבחן קרקע)", "הוראת תרופות ותקופות השבתת טיסה"),
    (68, 72, "dev", "join", "רמת לחות יחסית מרבית מותרת בתוך שקית מחסום לחות ESD MBB לפי כרטיס חיווי HIC", "אחסון כרטיסי אוויוניקה", "10% RH (אפייה ב-125°C אם חרג מעל 20%)", "תקן אריזה מוגנת ESD ובקרת לחות"),
    (79, 86, "dev", "override", "זמן הסגר וסריקה דינמית בקיוסק המדיה לכונן קשיח חיצוני מעל 64 GB לפני הלבנה", "180 שניות", "420 שניות ב-4 מנועים בלתי-תלויים", "בד\"ח עמדת קליטה והסגר למדיה נתיקה"),
    (91, 94, "dev", "join", "תוקף מרבי של היתר טיסה מיוחד לטיסת מבחן לאחר שינוי תצורה הנדסי זמני", "הרחבת מעטפת ניסוי", "14 ימים או 5 שעות טיסה (המוקדם מביניהם)", "ממשל כשירות אווירית והוראות שינוי TD"),

    # --- 18 HOLDOUT -> HOLDOUT INTER-DOCUMENT LINKS ---
    (14, 99, "holdout", "override", "לחץ הידראולי מינימלי במצבר הבלימה/התנעה של דוכיפת-9 בטמפרטורה מתחת ל-0°C", "2,720 PSI", "2,990 PSI", "עדכון מגבלות לחץ והשהייה בהוראת TD-2025-31"),
    (15, 99, "holdout", "override", "זמן השהייה מחייב לצינון מתנע בין התנעות רצופות בדוכיפת-9 לאחר ביטול התנעה חמה", "55 שנ'", "90 שנ'", "הוראת עדכון טכנית TD-2025-31"),
    (12, 13, "holdout", "override", "מהירות מעבר מרבית להטיית נאסל מעל 60° במצב חירום הידראולי בודד בתנשמת-ב'", "110K", "88K", "בד\"ח חירום מרוכז לצוות אוויר תנשמת-ב'"),
    (17, 100, "holdout", "override", "גובה טיסה מזערי מעל פני השטח (מעפ\"ש) באימון לילה הררי ללא מכ\"ם עוקב-קרקע", "400 רגל מעפ\"ש", "650 רגל מעפ\"ש", "הוראת אימוני טיסת לילה בגובה נמוך"),
    (18, 99, "holdout", "override", "טמפרטורת דיסק מעצור גלגלים מרבית להמראה חוזרת בלביא-מ' ביום חם מעל 35°C", "290°C", "235°C", "הוראת עדכון טכנית TD-2025-31"),
    (26, 30, "holdout", "join", "התנגדות נגד סיום (Termination Resistor) תקנית בקצה קו אפיק 1553B של מכ\"ם סופה-X", "ממשק אוויוניקה ראשי", "78.0 Ω ± 1.5%", "מדריך מהיר לאפיק MIL-STD-1553B ותקלות תזמון"),
    (27, 29, "holdout", "join", "קצב שידור מרבי בערוץ חוזר של מסוף רעם-Ku להעברת תמונת מכ\"ם ימי כריש-4", "מכ\"ם SAR ימי", "8.4 Mbps במוד QPSK חסין-גשם", "ספר מסוף תקשורת לוויינית רעם-Ku"),
    (39, 43, "holdout", "override", "טווח לחץ פתיחת שסתום הקזת אוויר BLEED במנוע CT7-8E בבדיקת דרג ב'", "86.0-90.0% NG", "87.4-91.2% NG בטמפרטורת תקן 15°C", "בד\"ח כיול ובדיקת שסתומי BLEED פנאומטיים"),
    (40, 42, "holdout", "join", "לחץ ואקום מזערי בשק הקשיה לתיקון חיפוי מרוכב מעל תא הצנרת ההידראולית 4000 PSI", "צנרת טיטניום 4,000 PSI", "0.82 bar (24.2 inHg) למשך 135 דקות", "ספר תיקון מבנים מרוכבים תעופתיים"),
    (41, 75, "holdout", "join", "מקדם בטיחות לקריעה סטטית ברצועת תלייה סינתטית המחוברת לאנקול החילוץ/מטען", "עומס מנוף 605 lb", "6:1 לעומת עומס העבודה המותר (WLL)", "ספר אביזרי תלייה ורצועות מטען חוץ"),
    (51, 55, "holdout", "override", "שיעור מהילת תרכיז קצף AFFF פלואורו-סינתטי לכיבוי שריפת דס\"ל JP-8 בשלולית עמוקה", "3.0%", "6.0% בלחץ תותח 14.5 bar", "טבלאות ריכוז קצף AFFF ולחצי בקבוקי כיבוי"),
    (53, 54, "holdout", "join", "סף אחוז גבול נפיצות תחתון (% LEL) מרבי מותר לכניסת עובד ללא מנ\"פ למכל דס\"ל מנוקז", "הארקת מכל < 10 Ω", "פחות מ-5% LEL וחמצן 19.5%-23.0%", "נוהל כניסה לחלל מוקף ומכלי דלק פנימיים"),
    (63, 64, "holdout", "join", "נפח חמצן גזי המופק מליטר אחד של חמצן נוזלי LOX בלחץ אטמוספרי תקני בפינוי מוטס", "ממיר LOX 10 ליטר", "860 ליטר גז חמצן ב-21°C", "ספר אובדן דיחוס מהיר וממירי LOX"),
    (63, 65, "holdout", "join", "זרם דליפה חשמלי מרבי מותר מכבלי מוניטור-דפיברילטור המחובר לנפגע בפינוי CSAR", "החייאת טראומה בהיטס", "45 μA במצב תקין / 85 μA בתקלה בודדת", "רישוי מכשור רפואי מוטס ותאימות EMI"),
    (74, 78, "holdout", "override", "מרחק הפרדה מזערי (QD) מבונקר בקבוצת סיכון HD 1.1 עם 4,000 kg NEW אל כביש ציבורי", "285 מטרים", "355 מטרים ללא סוללת עפר תקנית", "טבלאות מרחקי בטיחות כמות-מרחק QD"),
    (76, 77, "holdout", "join", "נקודת טל מרבית מותרת של גז חנקן יבש המשמש למילוי מכל שימור מנוע טורבינה", "גליל חנקן 2,200 PSI", "‎-54°C‎ או יבש יותר בלחץ חיובי 5.5 PSI", "ספר שימור מנועים במכלי משלוח אטומים"),
    (87, 90, "holdout", "override", "שיעור יתירות תיקון שגיאות קדמי (FEC) בדיודה האופטית בהעברת זרם וידאו חוזי מסווג", "15.0% יתירות", "24.5% יתירות עם חוצץ 512 MB", "תוספת כוונון FEC וקצב העברה בדיודה אופטית"),
    (96, 97, "holdout", "join", "זמן המתנה מרבי באובדן עורק פיקוד לכטב\"ם לפני הפעלת פרופיל חזרה אוטונומי לנקודת כינוס", "פרוזדור הפרדה 2,000 רגל", "95 שניות במטווח סגור / 35 שניות סמוך לנתיב אזרחי", "הוראת הפרדת תעבורה ופרוזדורי כטב\"ם"),
]


def slugify_anchor(heading: str) -> str:
    """Create GitHub-flavored Markdown Hebrew/English section anchor matching yanshuf style."""
    s = heading.strip().lower().replace("—", "-")
    s = re.sub(r"[\"״׳'`(),.:;/\\?!\[\]]+", "", s)
    s = re.sub(r"\s+", "-", s)
    return s


def fmt_num(val: float, decimals: int) -> str:
    if decimals == 0:
        n = int(round(val))
        return f"{n:,}" if n >= 1000 else str(n)
    return f"{val:.{decimals}f}"


def build_chapter_plan(doc: dict[str, Any]) -> list[dict[str, Any]]:
    """Allocate chapters and appendices across exact pages [start_page .. end_page] for 1..P."""
    total_pages = doc["pages"]
    bucket = doc["bucket"]
    domain = doc["domain"]
    bank = DOMAIN_CHAPTER_BANKS[domain]

    if bucket == "short":
        toc_pages = 1
        n_chaps = min(len(bank), max(4, min(7, (total_pages - 2) // 2)))
        n_apps = 1 if total_pages < 18 else 2
    elif bucket == "medium":
        toc_pages = 1
        n_chaps = min(len(bank), max(10, min(15, (total_pages - 5) // 5)))
        n_apps = 3
    else:
        toc_pages = 2
        n_chaps = min(len(bank), max(16, min(len(bank), (total_pages - 12) // 12)))
        n_apps = 4

    rng = random.Random(SEED + doc["num"] * 997)
    chosen_indices = sorted(rng.sample(range(len(bank)), n_chaps))
    sections: list[str] = []
    for idx, b_idx in enumerate(chosen_indices, start=1):
        sections.append(f"פרק {idx} — {bank[b_idx]}")
    for a_idx in range(n_apps):
        sections.append(APPENDIX_TITLES[a_idx])

    body_start = toc_pages + 1
    body_pages = total_pages - toc_pages
    n_sec = len(sections)
    base_span = body_pages // n_sec
    rem = body_pages % n_sec

    plan: list[dict[str, Any]] = []
    cur = body_start
    for i, title in enumerate(sections):
        span = max(1, base_span + (1 if i < rem else 0))
        plan.append({
            "sec_idx": i + 1,
            "heading": title,
            "anchor": slugify_anchor(title),
            "is_appendix": title.startswith("נספח"),
            "start_page": cur,
            "end_page": cur + span - 1,
        })
        cur += span
    plan[-1]["end_page"] = total_pages
    return plan


def generate_prose_paragraph(
    doc: dict[str, Any],
    sec_heading: str,
    page_num: int,
    slot_idx: int,
    seen_hashes: set[str],
) -> str:
    """Generate a physically coherent, grammatically clean Hebrew+English technical paragraph (zero duplicates)."""
    v = DOMAIN_VOCAB[doc["domain"]]
    specs = v["specs"]
    regimes = v["regimes"]
    sys_name = AVIATION_PLATFORMS[doc["platform"]]["name_he"] if "platform" in doc else doc["system"]

    attempt = 0
    while True:
        c1, m1, u1, lo1, hi1, dec1 = specs[(page_num * 3 + slot_idx + attempt) % len(specs)]
        c2, m2, u2, lo2, hi2, dec2 = specs[(page_num * 5 + slot_idx * 2 + 7 + attempt) % len(specs)]
        if c2 == c1:
            c2, m2, u2, lo2, hi2, dec2 = specs[(page_num + 5 + attempt) % len(specs)]
        regime = regimes[(page_num * 2 + slot_idx + attempt) % len(regimes)]

        frac1 = ((doc["num"] * 17 + page_num * 13 + slot_idx * 7 + attempt) % 89) / 88.0
        val_a = fmt_num(lo1 + frac1 * (hi1 - lo1), dec1)
        wait_s = int(12 + ((doc["num"] * 23 + page_num * 19 + slot_idx * 11 + attempt) % 165))
        tol_pct = round(1.5 + ((page_num + slot_idx + doc["num"]) % 8) * 0.5, 1)
        chan_code = f"CH-{(doc['num'] + page_num) % 16 + 1:02d}/{chr(65 + (slot_idx + page_num) % 6)}"
        style = (doc["num"] + page_num * 7 + slot_idx * 3 + attempt) % 8

        if style == 0:
            text = (
                f"במערכת {sys_name}, בקרת {c1} משולבת בלולאת משוב מול {c2} דרך ערוץ `{chan_code}`. "
                f"{regime}, יש לוודא כי ערך {m1} מתייצב על `{val_a} {u1}` בסטייה של עד `±{tol_pct}%`. "
                f"חריגה מעבר לסף זה למשך `{wait_s}` שניות תעביר אוטומטית את העומס לערוץ הגיבוי ותרשום אירוע בזיכרון."
            )
        elif style == 1:
            text = (
                f"הוראות \"{sec_heading}\" עבור {sys_name} קובעות את גבולות {m1} במכלול {c1}. "
                f"אין להמשיך בהפעלה {regime} כאשר הקריאה חוצה את `{val_a} {u1}` או כשמופיע פער מעל `{tol_pct}%` מול {c2}. "
                f"באי-התאמה הנמשכת מעל `{wait_s}` שניות יש לבודד את קו `{chan_code}` ולבצע בדיקת אימות."
            )
        elif style == 2:
            text = (
                f"שרידות {c1} במערך {sys_name} מבוססת על הפרדה מלאה מקווי ההזנה של {c2}. "
                f"בבדיקת דרג האחזקה נדרש לאמת התייצבות {m1} סביב `{val_a} {u1}` תוך `{wait_s}` שניות מרגע הפעלת ערוץ `{chan_code}`. "
                f"סטייה מצטברת מעל `{tol_pct}%` מערך הכיול מחייבת פתיחת דיווח טכני ובדיקת רכיבים."
            )
        elif style == 3:
            text = (
                f"{regime}, מנגנון ההגנה של {sys_name} דוגם במקביל את {c1} ואת תקינות {c2}. "
                f"בחציית מדרגת `{val_a} {u1}` במדד {m1} בערוץ `{chan_code}`, מופקת התראה ונחסמת העלאת הספק מעבר ל-`{100 - tol_pct:.1f}%`. "
                f"איפוס ההגבלה מותר לאחר השהיית צינון בת `{wait_s}` שניות ואימות היעדר תקלות נלוות."
            )
        elif style == 4:
            text = (
                f"תיאום הפעולה בין {c1} לבין {c2} קריטי לשמירת מעטפת הבטיחות של {sys_name} {regime}. "
                f"על הצוות לסרוק את ערוץ `{chan_code}` ולוודא כי {m1} נשמר סביב `{val_a} {u1}` עם מרווח ביטחון של `{tol_pct}%` מהגבול העליון. "
                f"תנודתיות הנמשכת מעל `{wait_s}` שניות מחייבת הפחתת עומס מבוקרת ומעבר למוד ייצוב משני."
            )
        elif style == 5:
            text = (
                f"בנהלי הבדיקה של {sys_name}, אימות {c1} קודם תמיד לשילוב {c2} למניעת עומס רגעי בצומת `{chan_code}`. "
                f"ערך הייחוס של {m1} בתנאי תקן עומד על `{val_a} {u1}` בסבולת שירות של `±{tol_pct}%`. "
                f"בהפעלה {regime} יש לתעד את הקריאה לאחר `{wait_s}` שניות ולהשוותה לנתוני הבסיס."
            )
        elif style == 6:
            text = (
                f"ירידת ביצועים במכלול {c1} של {sys_name} ניכרת לרוב בפיגור תגובה מול {c2} בערוץ `{chan_code}`. "
                f"תופעה זו מחריפה {regime} כאשר {m1} מתקרב אל `{val_a} {u1}` ורגישות הכיול עולה ב-`{tol_pct}%`. "
                f"לכן מוגדר חלון השהיה קשיח בן `{wait_s}` שניות לפני נעילה הגנתית אוטומטית."
            )
        else:
            text = (
                f"ליתירות תפקודית במערכת {sys_name} קיים קו הפרדה מבוקר בצומת `{chan_code}` בין {c1} לבין {c2}. "
                f"{regime}, המפריד נדרש לפעול תוך `{wait_s}` שניות מחציית `{val_a} {u1}` במדד {m1} ולמנוע זליגה מעל `{tol_pct}%`. "
                f"תקינות מנגנון ההפרדה תיבדק לפני כל שחרור להפעלה חוזרת."
            )

        h = hashlib.md5(text.encode("utf-8")).hexdigest()
        if h not in seen_hashes:
            seen_hashes.add(h)
            return text
        attempt += 1


def generate_spec_table(doc: dict[str, Any], page_num: int, n_rows: int = 5) -> str:
    """Generate a physically realistic mixed Hebrew/English markdown specification table."""
    v = DOMAIN_VOCAB[doc["domain"]]
    specs = v["specs"]
    code_fmt = v["code_fmt"]

    lines = [
        "| מכלול / פרמטר מבוקר | קוד בקרה | תחום תקין | סף חריגה | פעולת הגנה |",
        "|---------------------|----------|-----------|----------|------------|",
    ]
    for r in range(n_rows):
        comp, metric, unit, lo, hi, dec = specs[(page_num * 4 + r * 3 + doc["num"]) % len(specs)]
        short_comp = comp.split("(")[0].strip()
        code = code_fmt.format(n=(doc["num"] * 17 + page_num * 7 + r * 5) % 3800 + 101)
        span = hi - lo
        v_lo = lo + span * (0.10 + ((page_num + r) % 3) * 0.08)
        v_hi = lo + span * (0.72 + ((doc["num"] + r) % 3) * 0.07)
        v_lim = hi + span * (0.12 + (r % 3) * 0.05)
        dur = 6 + ((doc["num"] + page_num + r * 5) % 44)
        action = [
            f"מעבר ל-`BACKUP` תוך {dur} שנ'",
            "התראת צוות והפחתת הספק",
            f"ניתוק מגן מעל {dur} שנ'",
            "רישום תקלה ובדיקת דרג ב'",
            "איסור הפעלה (`NO-GO`)",
        ][(page_num + r + doc["num"]) % 5]
        lines.append(
            f"| {short_comp} ({metric}) | `{code}` | {fmt_num(v_lo, dec)} - {fmt_num(v_hi, dec)} {unit} | "
            f"< {fmt_num(v_lim, dec)} {unit} | {action} |"
        )
    return "\n".join(lines)


def generate_emergency_checklist(doc: dict[str, Any], page_num: int) -> str:
    """Generate an authentic IAF-style emergency checklist (`אבחנה:`, `אזהרה`, `פעולות:`, `הערה`)."""
    v = DOMAIN_VOCAB[doc["domain"]]
    specs = v["specs"]
    code_fmt = v["code_fmt"]

    c1, m1, u1, lo1, hi1, dec1 = specs[(page_num * 3 + doc["num"]) % len(specs)]
    c2, _, _, _, _, _ = specs[(page_num * 5 + doc["num"] + 4) % len(specs)]
    code_a = code_fmt.format(n=(doc["num"] * 19 + page_num * 11) % 3800 + 101)
    code_b = code_fmt.format(n=(doc["num"] * 23 + page_num * 13) % 3800 + 101)
    thresh = fmt_num(hi1 + (hi1 - lo1) * 0.08, dec1)
    wait_s = 10 + ((doc["num"] * 7 + page_num * 3) % 45)
    c1_short = c1.split("(")[0].strip()

    return "\n".join([
        f"### בד\"ח חירום — חריגת {m1} במכלול {c1_short} (נוהל {page_num}.{doc['num'] % 9 + 1})",
        "",
        "אבחנה:",
        f"1. הידלקות נורית אזהרה `{code_a}` וחיווי שמע נלווה.",
        f"2. חריגת {m1} ב-{c1} מעל `{thresh} {u1}` או אובדן תגובת ויסות.",
        f"3. ייתכן חיווי משני `{code_b}` במכלול {c2}.",
        "",
        "אזהרה",
        f"אין לבצע איפוס כפוי (`RESET`) של {c1_short} תחת עומס לפני אימות יציבות בערוץ הגיבוי.",
        "",
        "פעולות:",
        f"1. דרישת עומס / הספק — הפחת מיד מתחת לסף `{thresh} {u1}`.",
        f"2. בורר {c1_short} — העבר למצב `BACKUP / ISOLATE`.",
        f"3. המתן `{wait_s}` שניות ובדוק התייצבות חיווי מול {c2}.",
        "4. ניתן להיחלץ בערוץ גיבוי: המשך במעטפת מוגבלת; לא ניתן להיחלץ: בצע הדממה/נחיתה מיידית.",
        "",
        "הערה",
        f"בסיום האירוע חלה חובת פריקת קוד `{code_a}` ובדיקת דרג ב' לפני החזרה לכשירות.",
    ])


def build_platform_core_block(doc: dict[str, Any], planted_facts: list[dict[str, Any]]) -> str:
    """Render authentic Yanshuf-style platform dimensions, engine, rotor/speed, hydraulic & brake limits."""
    p = AVIATION_PLATFORMS[doc["platform"]]
    pname = f"{p['name_he']} ({p['code']})"

    planted_facts.extend([
        {"fact_id": f"D{doc['num']:03d}-PLT-LEN", "label_he": f"אורך כולל של {pname}", "code_en": "OVERALL LENGTH",
         "value": p["length_m"], "context": pname, "section": "פרק 1", "page": 2, "tier_hint": "tier1_or_tier3"},
        {"fact_id": f"D{doc['num']:03d}-PLT-MTOW", "label_he": f"משקל המראה מרבי של {pname}", "code_en": "MTOW",
         "value": p["mtow_lb"], "context": pname, "section": "פרק 1", "page": 2, "tier_hint": "tier1_or_tier3"},
        {"fact_id": f"D{doc['num']:03d}-PLT-VNE", "label_he": f"מהירות מרבית מותרת (VNE) של {pname}", "code_en": "VNE",
         "value": p["vne_kt"], "context": pname, "section": "פרק 1", "page": 2, "tier_hint": "tier2_or_tier3"},
        {"fact_id": f"D{doc['num']:03d}-PLT-TGT", "label_he": f"מגבלת TGT/ITT מרבית בהמראה (12 שנ') של {pname}", "code_en": "TGT MAX 12S",
         "value": p["tgt_takeoff_12s"], "context": pname, "section": "פרק 1", "page": 2, "tier_hint": "tier1_or_tier3"},
        {"fact_id": f"D{doc['num']:03d}-PLT-HYD", "label_he": f"לחץ הידראולי ראשי של {pname}", "code_en": "MAIN HYD PRESS",
         "value": p["hyd_main_psi"], "context": pname, "section": "פרק 1", "page": 2, "tier_hint": "tier3"},
    ])

    return "\n".join([
        f"### נתוני בסיס, ממדים ומגבלות ראשיות — {pname}",
        "",
        f"**ייעוד:** {p['category_he']}  |  **מערכת הנעה:** `{p['engine_model']}`  |  **צוות מזערי:** {p['crew_min']}",
        "",
        "| מדד / מגבלה | ערך מחייב |",
        "|-------------|-----------|",
        f"| אורך כולל | {p['length_m']} |",
        f"| אורך גוף | {p['fuselage_m']} |",
        f"| רוחב כולל | {p['width_m']} |",
        f"| גובה כולל | {p['height_m']} |",
        f"| {p['rotor_or_span_label']} | {p['rotor_or_span_m']} |",
        f"| משקל המראה מרבי (MTOW) | {p['mtow_lb']} |",
        f"| מהירות מרבית (VNE) | {p['vne_kt']} |",
        f"| מהירות מנוע בודד / גלישה | {p['oei_speed_kt']} |",
        f"| סל\"ד רוטור/מדחף ממושך (NR/NP) | {p['nr_cont']} |",
        f"| סל\"ד במהלך שינוי | {p['nr_trans']} |",
        f"| מגבלת מנוע TGT/ITT מרבי (עד 12 שנ') | {p['tgt_takeoff_12s']} |",
        f"| מגבלת מנוע TGT/ITT עד 30 דק' | {p['tgt_30min']} |",
        f"| מגבלת מנוע TGT/ITT ממושך | {p['tgt_cont']} |",
        f"| מגבלת NG ממושך / מרבי (12 שנ') | {p['ng_cont']} / {p['ng_12s']} |",
        f"| לחץ הידראולי ראשי | {p['hyd_main_psi']} |",
        f"| לחץ מינימלי ב-ACCUMULATOR להתנעת APU | {p['apu_accum_min_psi']} |",
        f"| מעצור רוטור / חניה (מצב PARK) | {p['rotor_brake_park_psi']} |",
        f"| מינימום דלק לנחיתה | {p['min_fuel_lb']} |",
        f"| מגבלת רוח להתנעה וכיבוי | {p['max_wind_start_kt']} |",
        f"| מגבלת מתלה מטען / תלייה | {p['cargo_hook_lb']} |",
        f"| מגבלת שיפוע מבצעי | {p['slope_ops_deg']} |",
    ])


def plan_document_features(
    docs_by_num: dict[int, dict[str, Any]],
    chapter_plans: dict[int, list[dict[str, Any]]],
) -> tuple[
    dict[int, dict[int, list[str]]],
    dict[int, list[dict[str, Any]]],
    dict[int, list[dict[str, Any]]],
    dict[int, list[dict[str, Any]]],
    dict[str, dict[str, list[dict[str, Any]]]],
]:
    """Pre-compute all planted page blocks, key_facts, intra-doc cross-refs, inter-doc cross-refs & polysemy index."""
    page_injections: dict[int, dict[int, list[str]]] = {n: {} for n in docs_by_num}
    key_facts_by_doc: dict[int, list[dict[str, Any]]] = {n: [] for n in docs_by_num}
    intra_refs_by_doc: dict[int, list[dict[str, Any]]] = {n: [] for n in docs_by_num}
    inter_refs_by_doc: dict[int, list[dict[str, Any]]] = {n: [] for n in docs_by_num}
    polysemy_registry: dict[str, dict[str, list[dict[str, Any]]]] = {
        fam["term_he"]: {"dev": [], "holdout": []} for fam in POLYSEMOUS_FAMILIES
    }

    def add_inj(dnum: int, pnum: int, block: str) -> None:
        page_injections[dnum].setdefault(pnum, []).append(block)

    # 1. Core Aviation Platform tables on first body page
    for dnum, doc in docs_by_num.items():
        first_body_page = chapter_plans[dnum][0]["start_page"]
        if "platform" in doc:
            blk = build_platform_core_block(doc, key_facts_by_doc[dnum])
            for kf in key_facts_by_doc[dnum]:
                kf["page"] = first_body_page
                kf["section"] = chapter_plans[dnum][0]["heading"]
            add_inj(dnum, first_body_page, blk)

    # 2. Plant Polysemous Term blocks per document across different chapters/pages (same term in multiple contexts!)
    for dnum, doc in docs_by_num.items():
        plan = chapter_plans[dnum]
        sys_label = AVIATION_PLATFORMS[doc["platform"]]["name_he"] if "platform" in doc else doc["system"]
        n_poly = 3 if doc["bucket"] == "short" else 4
        for k in range(n_poly):
            fam_idx = (dnum * 3 + k * 3) % len(POLYSEMOUS_FAMILIES)
            fam = POLYSEMOUS_FAMILIES[fam_idx]
            term = fam["term_he"]
            ctx_indices = [(dnum + k) % len(fam["contexts"])]
            if doc["bucket"] != "short" and k == 0:
                ctx_indices.append((dnum + k + 2) % len(fam["contexts"]))

            for sub_i, c_idx in enumerate(ctx_indices):
                ctx_title, metric_desc, unit, lo, hi, dec = fam["contexts"][c_idx]
                sec_slot = min(len(plan) - 1, 1 + ((k * 2 + sub_i * 4) % max(1, len(plan) - 2)))
                target_page = plan[sec_slot]["start_page"]
                sec_name = plan[sec_slot]["heading"]

                frac = ((dnum * 37 + fam_idx * 19 + c_idx * 29 + sub_i * 13) % 97) / 96.0
                val_str = f"{fmt_num(lo + frac * (hi - lo), dec)} {unit}"

                block = "\n".join([
                    f"### מפרט {term} — {ctx_title}",
                    "",
                    f"עבור **{sys_label}**, הנתון המחייב של **{term}** בהקשר {ctx_title} מופרד מתתי-מערכות אחרות:",
                    "",
                    f"| הקשר תפעולי | הגדרת המדד | ערך מחייב ({sys_label}) |",
                    "|-------------|------------|-------------------------|",
                    f"| {ctx_title} | {metric_desc} | **{val_str}** |",
                ])
                add_inj(dnum, target_page, block)

                key_facts_by_doc[dnum].append({
                    "fact_id": f"D{dnum:03d}-POLY-{fam_idx:02d}-{c_idx}",
                    "label_he": f"{term} ({ctx_title}) — {sys_label}",
                    "code_en": term,
                    "value": val_str,
                    "context": f"{sys_label} — {ctx_title}",
                    "section": sec_name,
                    "page": target_page,
                    "tier_hint": "tier3_polysemy",
                })
                polysemy_registry[term][doc["split"]].append({
                    "doc": f"doc-{dnum:03d}-{doc['slug']}.md",
                    "system": sys_label,
                    "context": ctx_title,
                    "value": val_str,
                    "page": target_page,
                })

    # 3. Plant 2 Domain-Pure Tier-2 Cross-Language (English Acronym <-> Everyday Hebrew Concept) blocks per doc
    for dnum, doc in docs_by_num.items():
        plan = chapter_plans[dnum]
        sys_label = AVIATION_PLATFORMS[doc["platform"]]["name_he"] if "platform" in doc else doc["system"]
        domain_bank = CROSS_LANG_BY_DOMAIN[doc["domain"]]
        for c_k in range(2):
            cl_idx = (dnum + c_k * 2) % len(domain_bank)
            acr, en_label, he_concept, unit, lo, hi, dec = domain_bank[cl_idx]
            sec_slot = min(len(plan) - 1, 2 + c_k * max(1, (len(plan) // 3)))
            pnum = min(plan[sec_slot]["end_page"], plan[sec_slot]["start_page"] + (1 if plan[sec_slot]["end_page"] > plan[sec_slot]["start_page"] else 0))
            sec_name = plan[sec_slot]["heading"]

            frac = ((dnum * 41 + cl_idx * 17 + c_k * 23) % 89) / 88.0
            val_num = fmt_num(lo + frac * (hi - lo), dec)
            val_str = f"{val_num}{unit}" if unit in (":1", "%") else f"{val_num} {unit}"

            block = "\n".join([
                f"### טבלת ספי בקרה וממשק תקני — `{acr}` ({sys_label})",
                "",
                "| Parameter Code | Technical Limit Descriptor | Certified Threshold |",
                "|----------------|----------------------------|---------------------|",
                f"| `{acr}-LIM-{dnum:03d}` | `{acr}` — {en_label} | **{val_str}** |",
            ])
            add_inj(dnum, pnum, block)
            key_facts_by_doc[dnum].append({
                "fact_id": f"D{dnum:03d}-XLANG-{acr}",
                "label_he": f"{he_concept} ({sys_label})",
                "code_en": f"{acr} — {en_label}",
                "value": val_str,
                "context": sys_label,
                "section": sec_name,
                "page": pnum,
                "tier_hint": "tier2_cross_language",
            })

    # 4. Plant 4 Deep-Page Facts (strictly page >= 155) in all 25 Long documents (Tier 4 TOC Deep Navigation)
    deep_topics = [
        ("לחץ פתיחת שסתום מעקף מסנן בקור קיצוני (‎-25°C‎)", "PSI", 115, 295, 0),
        ("זמן מרבי לשחרור נעילת חירום מכאנית בבדיקת דרג ד'", "שניות", 7.5, 24.5, 1),
        ("התנגדות בידוד מינימלית של צמת החיישנים המשנית בנספח הכיול", "MΩ", 42, 185, 0),
        ("קצב סחיפה מרבי מותר במוד גיבוי ללא סיוע חיצוני", "מעלות/שעה", 0.14, 1.92, 2),
        ("מומנט הידוק מיוחד לברגי תושבת החירום בביקורת עומק", "N·m", 64, 248, 0),
        ("טמפרטורת אחסון מרבית של ערכת האטמים הרזרבית באריזת שדה", "°C", 26, 39, 0),
    ]
    for dnum, doc in docs_by_num.items():
        if doc["bucket"] != "long":
            continue
        plan = chapter_plans[dnum]
        sys_label = AVIATION_PLATFORMS[doc["platform"]]["name_he"] if "platform" in doc else doc["system"]
        deep_secs = [s for s in plan if s["end_page"] >= 156]
        for dk in range(4):
            sec = deep_secs[(dk * max(1, len(deep_secs) // 4)) % len(deep_secs)]
            pnum = max(156, min(sec["end_page"], sec["start_page"] + (dk % max(1, sec["end_page"] - sec["start_page"] + 1))))
            t_label, unit, lo, hi, dec = deep_topics[(dnum + dk) % len(deep_topics)]
            frac = ((dnum * 53 + dk * 31) % 93) / 92.0
            val_str = f"{fmt_num(lo + frac * (hi - lo), dec)} {unit}"
            code = f"DEEP-{dnum:03d}-P{pnum}"

            block = "\n".join([
                f"### מפרט עומק מחייב ({sec['heading']}) — קוד `{code}`",
                "",
                f"נתון זה מוגדר בפרק עומק/נספח של **{sys_label}** ואינו נכלל בטבלאות התקציר בפרקי המבוא:",
                "",
                "| מזהה סעיף | פרמטר הנדסי מבוקר | ערך מחייב |",
                "|-----------|-------------------|-----------|",
                f"| `{code}` | {t_label} ({sys_label}) | **{val_str}** |",
            ])
            add_inj(dnum, pnum, block)
            key_facts_by_doc[dnum].append({
                "fact_id": f"D{dnum:03d}-DEEP-{dk + 1}",
                "label_he": f"{t_label} ({sys_label})",
                "code_en": code,
                "value": val_str,
                "context": f"{sys_label} ({sec['heading']})",
                "section": sec["heading"],
                "page": pnum,
                "tier_hint": "tier4_deep_page_155_plus",
            })

    # 5. Plant 2 Intra-Document Cross-Reference Override Pairs in EVERY document (200 pairs total)
    intra_templates = [
        ("מרווח ניקוז ובדיקת משקעים במערכת הסינון", "שעות פעולה", 150, 320, 60, 120,
         "בפעולה מתמשכת באזור מדברי מאובק או אובך כבד"),
        ("לחץ טעינה ראשוני במכל הגיבוי לפני הפעלה", "PSI", 2400, 3100, 3180, 3650,
         "בהפעלת חורף כאשר הטמפרטורה החיצונית נמוכה מ-‎-10°C‎"),
        ("זמן קירור מזערי לפני פתיחת מכסה המכלול לבדיקה", "דקות", 18, 34, 48, 75,
         "לאחר כיבוי חירום או חריגת טמפרטורה מעל סף הזהירות"),
        ("קצב ספיקה מבוקר מרבי במעגל השירות הראשי", "L/min", 95, 145, 58, 82,
         "בעת הפעלה במוד גיבוי חד-ערוצי או הזנת חירום בלבד"),
    ]
    for dnum, doc in docs_by_num.items():
        plan = chapter_plans[dnum]
        sys_label = AVIATION_PLATFORMS[doc["platform"]]["name_he"] if "platform" in doc else doc["system"]
        for ir_k in range(2):
            metric_he, unit, def_lo, def_hi, ovr_lo, ovr_hi, cond_he = intra_templates[(dnum + ir_k * 2) % len(intra_templates)]
            src_sec = plan[min(len(plan) - 2, ir_k)]
            dst_sec = plan[len(plan) - 1 - (1 - ir_k if len(plan) >= 4 else 0)]
            if dst_sec["start_page"] <= src_sec["start_page"]:
                dst_sec = plan[-1]

            src_page = src_sec["start_page"]
            dst_page = dst_sec["end_page"] if doc["bucket"] == "long" else dst_sec["start_page"]

            def_val_num = int(def_lo + ((dnum * 17 + ir_k * 29) % (def_hi - def_lo)))
            ovr_val_num = int(ovr_lo + ((dnum * 23 + ir_k * 31) % (ovr_hi - ovr_lo)))
            def_val = f"{fmt_num(def_val_num, 0)} {unit}"
            ovr_val = f"{fmt_num(ovr_val_num, 0)} {unit}"

            ref_phrase = f"להחרגה מחייבת {cond_he} ראה {dst_sec['heading']} (עמ' {dst_page})"
            src_block = "\n".join([
                f"### מגבלת בסיס והפניה להחרגות — {metric_he}",
                "",
                "| פרמטר | ערך תקני (תנאי בסיס) | תנאים מיוחדים והפניה מחייבת |",
                "|-------|----------------------|------------------------------|",
                f"| {metric_he} ({sys_label}) | **{def_val}** | {ref_phrase} |",
            ])
            dst_block = "\n".join([
                f"### הוראת החרגה מחייבת ({dst_sec['heading']}) — {metric_he}",
                "",
                f"> ⚠️ **החרגה גוברת על טבלת הבסיס (מעמ' {src_page}):** במערכת {sys_label}, **{cond_he}**, ערך הבסיס אינו תקף — הערך המחייב עבור {metric_he} הוא **{ovr_val}**.",
            ])
            add_inj(dnum, src_page, src_block)
            add_inj(dnum, dst_page, dst_block)

            intra_refs_by_doc[dnum].append({
                "ref_id": f"D{dnum:03d}-INTRA-{ir_k + 1}",
                "metric": f"{metric_he} ({sys_label})",
                "source_section": src_sec["heading"],
                "source_page": src_page,
                "default_value": def_val,
                "ref_text": ref_phrase,
                "target_section": dst_sec["heading"],
                "target_page": dst_page,
                "override_condition": cond_he,
                "override_value": ovr_val,
            })

    # 6. Plant 44 Inter-Document Cross-References (26 dev->dev, 18 holdout->holdout)
    for idx, (src_num, dst_num, split, kind, metric_he, base_val, updated_val, cond_he) in enumerate(INTER_DOC_LINKS_SPEC, start=1):
        src_doc = docs_by_num[src_num]
        dst_doc = docs_by_num[dst_num]
        assert src_doc["split"] == split and dst_doc["split"] == split, "Cross-split contamination forbidden!"

        src_plan = chapter_plans[src_num]
        dst_plan = chapter_plans[dst_num]
        src_sec = src_plan[min(len(src_plan) - 1, 1 + (idx % max(1, len(src_plan) - 2)))]
        dst_sec = dst_plan[min(len(dst_plan) - 1, (idx % max(1, len(dst_plan) - 1)))]
        src_page = src_sec["start_page"]
        dst_page = dst_sec["start_page"]

        src_fname = f"doc-{src_num:03d}-{src_doc['slug']}.md"
        dst_fname = f"doc-{dst_num:03d}-{dst_doc['slug']}.md"

        if kind == "override":
            src_blk = "\n".join([
                f"### סעיף בקרה והפניה לעדכון חיצוני — {metric_he}",
                "",
                f"- **ערך בסיס במהדורה זו:** `{base_val}`.",
                f"- **הפניה בין-מסמכית מחייבת:** עדכון מגבלה זו מופיע במסמך **{dst_doc['code']}** (`{dst_fname}`, {dst_sec['heading']}, עמ' {dst_page}) בנושא: *{cond_he}*.",
            ])
            dst_blk = "\n".join([
                f"### עדכון מחייב ({dst_doc['code']}) עבור `{src_fname}` — {metric_he}",
                "",
                "| מסמך בסיס מושפע | פרמטר מתוקן | ערך קודם שבוטל | ערך מעודכן ומחייב | תוקף ותנאי |",
                "|-----------------|-------------|----------------|-------------------|------------|",
                f"| `{src_fname}` ({src_doc['code']}) | {metric_he} | {base_val} | **{updated_val}** | {cond_he} |",
            ])
        else:
            src_blk = "\n".join([
                f"### קישור תפעולי-הנדסי למסמך משלים — {metric_he}",
                "",
                f"- **נתון ייחוס במסמך זה:** `{base_val}`.",
                f"- **השלמה מחייבת ממסמך עמית:** לערך הסף המשלים עבור *{metric_he}* ראה מסמך **{dst_doc['code']}** (`{dst_fname}`, {dst_sec['heading']}, עמ' {dst_page}).",
            ])
            dst_blk = "\n".join([
                f"### נתון משלים מוסמך ({dst_doc['code']}) עבור `{src_fname}` — {metric_he}",
                "",
                "| מסמך מפנה | הגדרה הנדסית משלימה | ערך מוסמך מחייב |",
                "|-----------|---------------------|-----------------|",
                f"| `{src_fname}` ({src_doc['code']}) | {metric_he} ({cond_he}) | **{updated_val}** |",
            ])

        add_inj(src_num, src_page, src_blk)
        add_inj(dst_num, dst_page, dst_blk)

        link_rec = {
            "ref_id": f"XDOC-{split.upper()}-{idx:02d}",
            "allowed_question_split": split,
            "relationship": kind,
            "source_doc": src_fname,
            "source_doc_code": src_doc["code"],
            "source_section": src_sec["heading"],
            "source_page": src_page,
            "target_doc": dst_fname,
            "target_doc_code": dst_doc["code"],
            "target_section": dst_sec["heading"],
            "target_page": dst_page,
            "metric": metric_he,
            "base_value": base_val,
            "updated_or_linked_value": updated_val,
            "condition": cond_he,
        }
        inter_refs_by_doc[src_num].append({"direction": "outgoing", **link_rec})
        inter_refs_by_doc[dst_num].append({"direction": "incoming", **link_rec})

    return page_injections, key_facts_by_doc, intra_refs_by_doc, inter_refs_by_doc, polysemy_registry


def render_document(
    doc: dict[str, Any],
    plan: list[dict[str, Any]],
    doc_injections: dict[int, list[str]],
    seen_hashes: set[str],
) -> str:
    """Render a P-page Markdown document calibrated to ~2,250-2,380 UTF-8 bytes & ~285-315 words/page (~23.5 MB total)."""
    dnum = doc["num"]
    total_pages = doc["pages"]
    toc_pages = 2 if doc["bucket"] == "long" else 1
    domain_info = DOMAINS[doc["domain"]]
    sys_label = AVIATION_PLATFORMS[doc["platform"]]["name_he"] if "platform" in doc else doc["system"]

    sec_by_page: dict[int, dict[str, Any]] = {}
    starts_on_page: dict[int, dict[str, Any]] = {}
    for sec in plan:
        starts_on_page[sec["start_page"]] = sec
        for p in range(sec["start_page"], sec["end_page"] + 1):
            sec_by_page[p] = sec

    pages_out: list[str] = []

    toc_lines_all = [
        f"{s['sec_idx']}. [{s['heading']}](#{s['anchor']}) — עמ' {s['start_page']}"
        for s in plan
    ]
    if toc_pages == 1:
        toc_chunks = [toc_lines_all]
    else:
        mid = (len(toc_lines_all) + 1) // 2
        toc_chunks = [toc_lines_all[:mid], toc_lines_all[mid:]]

    for tp_idx in range(toc_pages):
        pnum = tp_idx + 1
        blocks: list[str] = []
        if pnum == 1:
            blocks.append(f"# {doc['title']}")
            blocks.append(
                f"**{doc['date']} | {domain_info['branch']}**\n\n"
                f"**סימון מסמך:** `{doc['code']}`  |  **תחום:** {domain_info['name_he']}  |  "
                f"**היקף:** {total_pages} עמודים  |  **מערכת ייחוס:** {sys_label}"
            )
            blocks.append("---")
            blocks.append("## תוכן עניינים\n\n" + "\n".join(toc_chunks[0]))
        else:
            blocks.append("## תוכן עניינים (המשך — עמ' 2)\n\n" + "\n".join(toc_chunks[1]))

        blocks.append(
            "### תוקף, בקרת מהדורות והנחיות שימוש\n\n"
            "| מהדורה | תאריך פרסום | מהות העדכון | סמכות מאשרת |\n"
            "|--------|-------------|-------------|-------------|\n"
            f"| 1.0 | ינואר 2021 | מהדורת יסוד מוסמכת עבור {sys_label} | ראש ענף הנדסה |\n"
            f"| 2.4 | מאי 2023 | שילוב טבלאות סביבה, קודי תקלות והחרגות קיצון | רע\"ן ספרות ובטיחות |\n"
            f"| 3.{dnum % 9 + 1} | {doc['date']} | עדכון מגבלות מחייב, הפניות בין-מסמכיות ונספחי כיול | להק הציוד / תו\"ל |"
        )

        slot = 0
        while True:
            cur_text = "\n\n".join(blocks)
            if len(cur_text.encode("utf-8")) >= 1900 and len(cur_text.split()) >= 260:
                break
            blocks.append(generate_prose_paragraph(doc, "מבוא והוראות כלליות", pnum, slot, seen_hashes))
            slot += 1

        blocks.append(f"*(עמ' {pnum})*")
        pages_out.append("\n\n".join(blocks))

    for pnum in range(toc_pages + 1, total_pages + 1):
        sec = sec_by_page[pnum]
        blocks = []

        if pnum in starts_on_page:
            blocks.append(f"## {sec['heading']}")
        else:
            sub_num = pnum - sec["start_page"] + 1
            blocks.append(f"### סעיף {sec['sec_idx']}.{sub_num} — {sec['heading'].split('—')[-1].strip()} (המשך)")

        for inj in doc_injections.get(pnum, []):
            blocks.append(inj)

        slot = 0
        used_table = any("|---" in b for b in blocks)
        used_checklist = False

        while True:
            cur_text = "\n\n".join(blocks)
            cur_bytes = len(cur_text.encode("utf-8"))
            cur_words = len(cur_text.split())
            if cur_bytes >= 1900 and cur_words >= 262:
                break

            rem_bytes = 2080 - cur_bytes
            mode = (dnum + pnum * 3 + slot) % 5

            if not used_checklist and rem_bytes >= 880 and (doc.get("style") == "emergency" or mode == 1):
                blocks.append(generate_emergency_checklist(doc, pnum))
                used_checklist = True
            elif not used_table and rem_bytes >= 680 and mode in (0, 2, 3):
                n_rows = 6 if rem_bytes >= 920 else 5
                blocks.append(generate_spec_table(doc, pnum, n_rows=n_rows))
                used_table = True
            elif rem_bytes < 480:
                sp_comp, sp_m, sp_u, sp_lo, sp_hi, sp_dec = DOMAIN_VOCAB[doc["domain"]]["specs"][
                    (pnum + dnum) % len(DOMAIN_VOCAB[doc["domain"]]["specs"])
                ]
                warn_val = fmt_num(sp_hi, sp_dec)
                blocks.append(
                    f"> ⚠️ **הערת בקרה (עמ' {pnum}):** במערכת **{sys_label}**, חריגת {sp_m} ב-{sp_comp.split('(')[0].strip()} "
                    f"מעל `{warn_val} {sp_u}` מחייבת רישום ביומן ואימות כפול לפני הפעלה חוזרת."
                )
                cur_after = "\n\n".join(blocks)
                if len(cur_after.encode("utf-8")) < 1880 or len(cur_after.split()) < 260:
                    blocks.append(generate_prose_paragraph(doc, sec["heading"], pnum, slot + 20, seen_hashes))
                break
            else:
                blocks.append(generate_prose_paragraph(doc, sec["heading"], pnum, slot, seen_hashes))
            slot += 1

        if pnum == total_pages:
            blocks.append(f"*סוף מסמך מבוקר `{doc['code']}` — מהדורה רשמית ({doc['date']})*")
        blocks.append(f"*(עמ' {pnum})*")
        pages_out.append("\n\n".join(blocks))

    return "\n\n---\n\n".join(pages_out) + "\n"


def generate_corpus(out_dir: Path, manifest_path: Path) -> dict[str, Any]:
    """Deterministically generate all 100 Markdown documents and `corpus-10k-manifest.json`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    for old_md in out_dir.glob("*.md"):
        old_md.unlink()

    docs_by_num = {d["num"]: d for d in sorted(DOC_SPECS, key=lambda x: x["num"])}
    assert len(docs_by_num) == 100, f"Expected 100 DOC_SPECS, got {len(docs_by_num)}"

    chapter_plans = {n: build_chapter_plan(doc) for n, doc in docs_by_num.items()}
    page_injections, key_facts_by_doc, intra_refs_by_doc, inter_refs_by_doc, polysemy_registry = plan_document_features(
        docs_by_num, chapter_plans
    )

    seen_hashes: set[str] = set()
    manifest_docs: list[dict[str, Any]] = []

    total_pages = 0
    total_chars = 0
    total_bytes = 0
    total_words = 0

    domain_stats: dict[str, dict[str, int]] = {
        k: {"docs": 0, "dev_docs": 0, "holdout_docs": 0, "pages": 0} for k in DOMAINS
    }
    bucket_stats: dict[str, dict[str, int]] = {
        b: {"docs": 0, "dev_docs": 0, "holdout_docs": 0, "pages": 0, "min_pages": 9999, "max_pages": 0}
        for b in ("short", "medium", "long")
    }

    for dnum in sorted(docs_by_num):
        doc = docs_by_num[dnum]
        fname = f"doc-{dnum:03d}-{doc['slug']}.md"
        fpath = out_dir / fname
        plan = chapter_plans[dnum]

        md_text = render_document(doc, plan, page_injections[dnum], seen_hashes)
        md_bytes = md_text.encode("utf-8")
        fpath.write_bytes(md_bytes)

        p_count = len(re.findall(r"\*\(עמ' \d+\)\*", md_text))
        c_count = len(md_text)
        b_count = len(md_bytes)
        w_count = len(md_text.split())
        l_count = md_text.count("\n")

        total_pages += p_count
        total_chars += c_count
        total_bytes += b_count
        total_words += w_count

        ds = domain_stats[doc["domain"]]
        ds["docs"] += 1
        ds[f"{doc['split']}_docs"] += 1
        ds["pages"] += p_count

        bs = bucket_stats[doc["bucket"]]
        bs["docs"] += 1
        bs[f"{doc['split']}_docs"] += 1
        bs["pages"] += p_count
        bs["min_pages"] = min(bs["min_pages"], p_count)
        bs["max_pages"] = max(bs["max_pages"], p_count)

        absent_for_doc = (
            AVIATION_PLATFORMS[doc["platform"]]["absent"]
            if "platform" in doc
            else [GLOBALLY_ABSENT_TOPICS[dnum % len(GLOBALLY_ABSENT_TOPICS)]]
        )

        manifest_docs.append({
            "doc_id": f"doc-{dnum:03d}",
            "filename": fname,
            "title": doc["title"],
            "doc_code": doc["code"],
            "publication_date": doc["date"],
            "split": doc["split"],
            "domain": doc["domain"],
            "domain_he": DOMAINS[doc["domain"]]["name_he"],
            "length_bucket": doc["bucket"],
            "page_count": p_count,
            "char_count": c_count,
            "byte_count": b_count,
            "word_count": w_count,
            "line_count": l_count,
            "subject": (
                f"{AVIATION_PLATFORMS[doc['platform']]['name_he']} ({AVIATION_PLATFORMS[doc['platform']]['code']})"
                if "platform" in doc else doc["system"]
            ),
            "toc_summary": [
                {"section_num": s["sec_idx"], "heading": s["heading"], "start_page": s["start_page"], "end_page": s["end_page"]}
                for s in plan
            ],
            "planted_intra_cross_refs": intra_refs_by_doc[dnum],
            "planted_inter_cross_refs": inter_refs_by_doc[dnum],
            "key_facts": key_facts_by_doc[dnum],
            "deliberately_absent_topics": absent_for_doc,
        })

    manifest = {
        "_anti_overfit_notice": (
            "CRITICAL: ENGINEER MUST NEVER READ HOLDOUT ENTRIES (split == 'holdout') IN THIS MANIFEST "
            "OR ANY HOLDOUT QUESTIONS/GRADES."
        ),
        "seed": SEED,
        "generated_at": "2026-12-26T00:00:00Z",
        "corpus_dir": str(out_dir),
        "stats": {
            "total_docs": len(manifest_docs),
            "dev_docs": sum(1 for d in manifest_docs if d["split"] == "dev"),
            "holdout_docs": sum(1 for d in manifest_docs if d["split"] == "holdout"),
            "total_pages": total_pages,
            "total_chars": total_chars,
            "total_bytes": total_bytes,
            "total_mb_decimal": round(total_bytes / 1_000_000, 2),
            "total_mib_binary": round(total_bytes / (1024 * 1024), 2),
            "total_words": total_words,
            "avg_chars_per_page": round(total_chars / total_pages, 1),
            "avg_bytes_per_page": round(total_bytes / total_pages, 1),
            "avg_words_per_page": round(total_words / total_pages, 1),
            "unique_prose_paragraphs": len(seen_hashes),
            "intra_doc_cross_refs": sum(len(d["planted_intra_cross_refs"]) for d in manifest_docs),
            "inter_doc_cross_refs_total": len(INTER_DOC_LINKS_SPEC),
            "inter_doc_cross_refs_dev": sum(1 for x in INTER_DOC_LINKS_SPEC if x[2] == "dev"),
            "inter_doc_cross_refs_holdout": sum(1 for x in INTER_DOC_LINKS_SPEC if x[2] == "holdout"),
            "length_buckets": bucket_stats,
            "domains": domain_stats,
        },
        "globally_absent_topics_for_tier6": GLOBALLY_ABSENT_TOPICS,
        "polysemous_term_families": polysemy_registry,
        "documents": manifest_docs,
    }

    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def verify_corpus(out_dir: Path, manifest_path: Path) -> None:
    """Comprehensive verification of the 100-doc / ~10,000-page corpus and manifest."""
    errors: list[str] = []

    if not manifest_path.exists():
        raise SystemExit(f"[FAIL] Manifest not found: {manifest_path}")
    if not out_dir.exists():
        raise SystemExit(f"[FAIL] Corpus directory not found: {out_dir}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    md_files = sorted(out_dir.glob("*.md"))
    if len(md_files) != 100:
        errors.append(f"Expected 100 .md files, found {len(md_files)}")

    docs = manifest.get("documents", [])
    if len(docs) != 100:
        errors.append(f"Expected 100 manifest document entries, found {len(docs)}")

    dev_count = sum(1 for d in docs if d["split"] == "dev")
    holdout_count = sum(1 for d in docs if d["split"] == "holdout")
    if (dev_count, holdout_count) != (60, 40):
        errors.append(f"Expected 60 dev / 40 holdout split, got {dev_count} / {holdout_count}")

    domains_seen = {d["domain"] for d in docs}
    if len(domains_seen) < 8:
        errors.append(f"Expected >= 8 domains, found {len(domains_seen)}")

    short_docs = [d for d in docs if d["length_bucket"] == "short"]
    med_docs = [d for d in docs if d["length_bucket"] == "medium"]
    long_docs = [d for d in docs if d["length_bucket"] == "long"]
    if (len(short_docs), len(med_docs), len(long_docs)) != (25, 50, 25):
        errors.append(f"Bucket counts mismatch: short={len(short_docs)}, medium={len(med_docs)}, long={len(long_docs)}")

    total_pages = 0
    total_bytes = 0
    total_chars = 0
    total_words = 0
    pages_by_fname: dict[str, dict[int, str]] = {}

    for d in docs:
        fp = out_dir / d["filename"]
        if not fp.exists():
            errors.append(f"Missing file {fp}")
            continue
        raw = fp.read_bytes()
        if not raw:
            errors.append(f"Empty file {fp}")
            continue
        try:
            txt = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            errors.append(f"Invalid UTF-8 in {fp}: {exc}")
            continue

        total_bytes += len(raw)
        total_chars += len(txt)
        total_words += len(txt.split())

        if "lorem ipsum" in txt.lower():
            errors.append(f"Lorem ipsum detected in {d['filename']}")
        if not txt.startswith("# "):
            errors.append(f"Missing `# Title` header in {d['filename']}")
        if "## תוכן עניינים" not in txt:
            errors.append(f"Missing `## תוכן עניינים` in {d['filename']}")

        markers = [int(m) for m in re.findall(r"\*\(עמ' (\d+)\)\*", txt)]
        expected_markers = list(range(1, d["page_count"] + 1))
        if markers != expected_markers:
            errors.append(f"{d['filename']}: page markers mismatch (got {len(markers)} markers vs expected 1..{d['page_count']})")
        total_pages += len(markers)

        b = d["length_bucket"]
        pc = len(markers)
        if b == "short" and not (10 <= pc <= 35):
            errors.append(f"{d['filename']}: short doc page count {pc} outside 10..35")
        elif b == "medium" and not (60 <= pc <= 140):
            errors.append(f"{d['filename']}: medium doc page count {pc} outside 60..140")
        elif b == "long" and not (160 <= pc <= 350):
            errors.append(f"{d['filename']}: long doc page count {pc} outside 160..350")

        raw_pages = txt.split("\n\n---\n\n")
        pmap: dict[int, str] = {}
        for rp in raw_pages:
            m = re.search(r"\*\(עמ' (\d+)\)\*", rp)
            if m:
                pmap[int(m.group(1))] = rp
        pages_by_fname[d["filename"]] = pmap

        for toc_item in d["toc_summary"]:
            sp = toc_item["start_page"]
            hd = toc_item["heading"]
            if f"## {hd}" not in pmap.get(sp, ""):
                errors.append(f"{d['filename']}: TOC heading `{hd}` not found on its claimed start_page {sp}")
            if f"— עמ' {sp}" not in pmap.get(1, "") and f"— עמ' {sp}" not in pmap.get(2, ""):
                errors.append(f"{d['filename']}: TOC link for page {sp} missing on TOC pages")

        for kf in d["key_facts"]:
            if kf["value"] not in pmap.get(kf["page"], ""):
                errors.append(f"{d['filename']}: key_fact {kf['fact_id']} value `{kf['value']}` missing on page {kf['page']}")

        for ir in d["planted_intra_cross_refs"]:
            if ir["default_value"] not in pmap.get(ir["source_page"], ""):
                errors.append(f"{d['filename']}: intra_ref {ir['ref_id']} default `{ir['default_value']}` missing on p.{ir['source_page']}")
            if f"עמ' {ir['target_page']}" not in pmap.get(ir["source_page"], ""):
                errors.append(f"{d['filename']}: intra_ref {ir['ref_id']} page pointer `עמ' {ir['target_page']}` missing on p.{ir['source_page']}")
            if ir["override_value"] not in pmap.get(ir["target_page"], ""):
                errors.append(f"{d['filename']}: intra_ref {ir['ref_id']} override `{ir['override_value']}` missing on p.{ir['target_page']}")

        for absent_str in GLOBALLY_ABSENT_TOPICS:
            if absent_str in txt:
                errors.append(f"{d['filename']}: globally absent Tier-6 string `{absent_str}` unexpectedly found!")

    split_by_fname = {d["filename"]: d["split"] for d in docs}
    for d in docs:
        for xr in d["planted_inter_cross_refs"]:
            if xr["direction"] != "outgoing":
                continue
            sf, tf = xr["source_doc"], xr["target_doc"]
            if split_by_fname.get(sf) != split_by_fname.get(tf):
                errors.append(f"Inter-doc split leak between {sf} and {tf}!")
            if tf not in pages_by_fname.get(sf, {}).get(xr["source_page"], ""):
                errors.append(f"{sf}: outgoing ref to `{tf}` missing on p.{xr['source_page']}")
            if xr["updated_or_linked_value"] not in pages_by_fname.get(tf, {}).get(xr["target_page"], ""):
                errors.append(f"{tf}: target value `{xr['updated_or_linked_value']}` missing on p.{xr['target_page']}")

    if not (9800 <= total_pages <= 10500):
        errors.append(f"Total pages {total_pages} outside required 9,800..10,500 range")

    avg_words = total_words / max(1, total_pages)
    avg_bytes = total_bytes / max(1, total_pages)
    avg_chars = total_chars / max(1, total_pages)
    if not (275 <= avg_words <= 355):
        errors.append(f"Average words/page {avg_words:.1f} outside calibrated ~280-350 range")

    mb_dec = total_bytes / 1_000_000
    mib_bin = total_bytes / (1024 * 1024)
    if not (20.0 <= mb_dec <= 25.5 and 19.0 <= mib_bin <= 24.5):
        errors.append(f"Total corpus size {mib_bin:.2f} MiB ({mb_dec:.2f} MB) outside expected ~20-24 MB envelope")

    if errors:
        print(f"[VERIFY FAILED] {len(errors)} error(s):", file=sys.stderr)
        for e in errors[:25]:
            print(f"  - {e}", file=sys.stderr)
        raise SystemExit(1)

    print(
        f"[VERIFY OK] 100 valid UTF-8 Markdown files | {total_pages:,} total pages | "
        f"{mib_bin:.2f} MiB ({mb_dec:.2f} MB) | {avg_bytes:.0f} bytes/page ({avg_chars:.0f} chars/page) | "
        f"{avg_words:.1f} words/page | 8 domains | 60 dev / 40 holdout | "
        f"TOC + key_facts + 200 intra-refs + 44 inter-refs 100% verified."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate or verify the Aristo 10,000-page Hebrew benchmark corpus.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Target corpus directory")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST, help="Target manifest JSON path")
    parser.add_argument("--verify", action="store_true", help="Verify existing generated corpus and manifest")
    args = parser.parse_args()

    if args.verify:
        verify_corpus(args.out_dir, args.manifest)
        return

    manifest = generate_corpus(args.out_dir, args.manifest)
    s = manifest["stats"]
    print(
        f"Generated {s['total_docs']} documents ({s['dev_docs']} dev / {s['holdout_docs']} holdout) -> {args.out_dir}\n"
        f"Total pages: {s['total_pages']:,} | Size: {s['total_mib_binary']} MiB ({s['total_mb_decimal']} MB) | "
        f"Avg: {s['avg_bytes_per_page']} bytes/page ({s['avg_chars_per_page']} chars/page), {s['avg_words_per_page']} words/page | "
        f"Unique prose paragraphs: {s['unique_prose_paragraphs']:,}"
    )
    verify_corpus(args.out_dir, args.manifest)


if __name__ == "__main__":
    main()
