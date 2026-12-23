# Images Comparision of eggplant-brinjal,pea-peas, lemons-citrus etc
# Get all unique-image rows with unknown crop
from PIL import Image
import os
import matplotlib.pyplot as plt


unknown = train_img[train_img["crop"] == "unknown"]

# Count dataset sources
print(unknown["dataset_source"].value_counts())

samples = train_img[train_img["crop"]=="pepper"].sample(10, random_state=42)


for _, row in samples.iterrows():

    print("="*70)
    print(f"Image ID       : {row['image_id']}")
    print(f"Crop           : {row['crop']}")
    print(f"Disease        : {row['disease']}")
    print(f"Severity       : {row['severity']}")
    print(f"Category       : {row['category']}")
    print(f"Dataset Source : {row['dataset_source']}")
    print()

    img = Image.open(os.path.join("/content", row["image_path"]))

    plt.figure(figsize=(5,5))
    plt.imshow(img)
    plt.axis("off")
    plt.show()

    samples = train_img[train_img["crop"]=="pepper bell"].sample(10, random_state=42)

for _, row in samples.iterrows():

    print("="*70)
    print(f"Image ID       : {row['image_id']}")
    print(f"Crop           : {row['crop']}")
    print(f"Disease        : {row['disease']}")
    print(f"Severity       : {row['severity']}")
    print(f"Category       : {row['category']}")
    print(f"Dataset Source : {row['dataset_source']}")
    print()

    img = Image.open(os.path.join("/content", row["image_path"]))

    plt.figure(figsize=(5,5))
    plt.imshow(img)
    plt.axis("off")
    plt.show()

samples = train_img[train_img["crop"]=="citrus"].sample(3, random_state=42)

for _, row in samples.iterrows():

    print("="*70)
    print(f"Image ID       : {row['image_id']}")
    print(f"Crop           : {row['crop']}")
    print(f"Disease        : {row['disease']}")
    print(f"Severity       : {row['severity']}")
    print(f"Category       : {row['category']}")
    print(f"Dataset Source : {row['dataset_source']}")
    print()

    img = Image.open(os.path.join("/content", row["image_path"]))

    plt.figure(figsize=(5,5))
    plt.imshow(img)
    plt.axis("off")
    plt.show()

samples = train_img[train_img["crop"]=="orange"].sample(10, random_state=42)

for _, row in samples.iterrows():

    print("="*70)
    print(f"Image ID       : {row['image_id']}")
    print(f"Crop           : {row['crop']}")
    print(f"Disease        : {row['disease']}")
    print(f"Severity       : {row['severity']}")
    print(f"Category       : {row['category']}")
    print(f"Dataset Source : {row['dataset_source']}")
    print()

    img = Image.open(os.path.join("/content", row["image_path"]))

    plt.figure(figsize=(5,5))
    plt.imshow(img)
    plt.axis("off")
    plt.show()

samples = train_img[train_img["crop"]=="lemon"].sample(10, random_state=42)

for _, row in samples.iterrows():

    print("="*70)
    print(f"Image ID       : {row['image_id']}")
    print(f"Crop           : {row['crop']}")
    print(f"Disease        : {row['disease']}")
    print(f"Severity       : {row['severity']}")
    print(f"Category       : {row['category']}")
    print(f"Dataset Source : {row['dataset_source']}")
    print()

    img = Image.open(os.path.join("/content", row["image_path"]))

    plt.figure(figsize=(5,5))
    plt.imshow(img)
    plt.axis("off")
    plt.show()

samples = train_img[train_img["crop"]=="eggplant brinjal"].sample(10, random_state=42)

for _, row in samples.iterrows():

    print("="*70)
    print(f"Image ID       : {row['image_id']}")
    print(f"Crop           : {row['crop']}")
    print(f"Disease        : {row['disease']}")
    print(f"Severity       : {row['severity']}")
    print(f"Category       : {row['category']}")
    print(f"Dataset Source : {row['dataset_source']}")
    print()

    img = Image.open(os.path.join("/content", row["image_path"]))

    plt.figure(figsize=(5,5))
    plt.imshow(img)
    plt.axis("off")
    plt.show()

samples = train_img[train_img["crop"]=="peas"].sample(10, random_state=42)

for _, row in samples.iterrows():

    print("="*70)
    print(f"Image ID       : {row['image_id']}")
    print(f"Crop           : {row['crop']}")
    print(f"Disease        : {row['disease']}")
    print(f"Severity       : {row['severity']}")
    print(f"Category       : {row['category']}")
    print(f"Dataset Source : {row['dataset_source']}")
    print()

    img = Image.open(os.path.join("/content", row["image_path"]))

    plt.figure(figsize=(5,5))
    plt.imshow(img)
    plt.axis("off")
    plt.show()

samples = train_img[train_img["crop"]=="pea"].sample(10, random_state=42)

for _, row in samples.iterrows():

    print("="*70)
    print(f"Image ID       : {row['image_id']}")
    print(f"Crop           : {row['crop']}")
    print(f"Disease        : {row['disease']}")
    print(f"Severity       : {row['severity']}")
    print(f"Category       : {row['category']}")
    print(f"Dataset Source : {row['dataset_source']}")
    print()

    img = Image.open(os.path.join("/content", row["image_path"]))

    plt.figure(figsize=(5,5))
    plt.imshow(img)
    plt.axis("off")
    plt.show()

# VQA Check of 12600 data

cols = [
    "crop",
    "disease",
    "category",
    "severity",
    "question_category",
    "cognitive_level",
    "dataset_source"
]

for col in cols:
    print("\n \n" + "="*60)
    print(col.upper())
    print("="*60)

    print(df[col].value_counts(dropna=False).head(38))

    print("\nUnique values:", df[col].nunique())

 
# ============================================================
# CROP
# ============================================================
# crop
# tomato        12430
# unknown        8038
# corn           6693
# mango          6298
# orange         4324
# grape          3288
# rice           3251
# litchi         1788
# peach          1506
# sunflower      1433
# soybean        1426
# potato         1312
# apple          1187
# peas           1133
# cherry          908
# tea             834
# pea             831
# cotton          800
# citrus          751
# strawberry      593
# Name: count, dtype: int64

# Unique values: 38

 
# ============================================================
# DISEASE
# ============================================================
# disease
# unknown                   9512
# healthy                   8802
# huanglongbing             3754
# bacterial spot            3394
# yellow leaf curl virus    2980
# powdery mildew            2738
# late blight               2462
# maize lethal necrosis     1719
# early blight              1683
# maize streak virus        1682
# anthracnose               1534
# leaf curl virus           1416
# target spot               1109
# common rust               1072
# downy mildew              1037
# blast                      941
# septoria leaf spot         938
# gall midge                 894
# black rot                  829
# senescence or dry          806
# Name: count, dtype: int64

# Unique values: 94

 
# ============================================================
# CATEGORY
# ============================================================
# category
# disease               54070
# healthy                8871
# senescence              806
# natural_senescence       42
# Name: count, dtype: int64

# Unique values: 4

 
# ============================================================
# SEVERITY
# ============================================================
# severity
# UNKNOWN     22993
# MODERATE    21186
# SEVERE      13798
# MILD         4481
# HEALTHY      1331
# Name: count, dtype: int64

# Unique values: 5

 
# ============================================================
# QUESTION_CATEGORY
# ============================================================
# question_category
# Specific Disease Identification    16612
# Causal Reasoning                    9243
# Plant Species Identification        9084
# Comprehensive Description           7434
# Detailed Verification               7142
# General Health Assessment           5588
# Counterfactual Reasoning            5166
# Visual Attribute Grounding          3057
# NaN                                  243
# Existence & Sanity Check             220
# Name: count, dtype: int64

# Unique values: 9

 
# ============================================================
# COGNITIVE_LEVEL
# ============================================================
# cognitive_level
# Level 3 (Reasoning)       38455
# Level 1 (Foundational)    14892
# Level 2 (Analysis)        10199
# NaN                         243
# Name: count, dtype: int64

# Unique values: 3

 
# ============================================================
# DATASET_SOURCE
# ============================================================
# dataset_source
# PlantVQA           47625
# PlantVillageVQA    16164
# Name: count, dtype: int64

# Unique values: 2

image_df = df.drop_duplicates("image_id")

for col in [
    "crop",
    "disease",
    "category",
    "severity",
    "dataset_source"
]:
    print("\n" + "="*50)
    print(col.upper())
    print("="*50)

    print(image_df[col].value_counts().head(39))


# ==================================================
# CROP
# ==================================================
# crop
# tomato              2203
# unknown             1992
# corn                1248
# mango               1122
# grape                657
# orange               591
# rice                 483
# soybean              477
# litchi               346
# apple                337
# peach                280
# sunflower            259
# potato               237
# citrus               224
# cherry               203
# tea                  192
# peas                 176
# blueberry            155
# strawberry           147
# cotton               127
# pepper               124
# pea                  123
# pepper bell          111
# bottle gourd         108
# squash                93
# rubber                78
# papaya                76
# hibiscus              65
# arabian jasmine       63
# bitter gourd          57
# jackfruit             54
# eggplant brinjal      48
# lemon                 45
# raspberry             38
# cucumber              24
# eggplant              15
# cauliflower           11
# guava                 11
# Name: count, dtype: int64

# ==================================================
# DISEASE
# ==================================================
# disease
# healthy                   2607
# unknown                   2171
# huanglongbing              669
# bacterial spot             650
# late blight                482
# powdery mildew             453
# yellow leaf curl virus     430
# early blight               324
# leaf curl virus            315
# senescence or dry          267
# anthracnose                252
# maize lethal necrosis      252
# maize streak virus         237
# target spot                216
# septoria leaf spot         214
# downy mildew               152
# black rot                  146
# common rust                140
# blast                      137
# gall midge                 136
# scab                       113
# bacterial leaf blight      106
# ascochyta blight           105
# sooty mold                 102
# brown spot                 102
# esca (black measles)        98
# wilted                      94
# bacterial canker            92
# spider mites                90
# dieback                     72
# yellow mosaic virus         71
# botrytis blight             65
# northern leaf blight        65
# leaf scorch                 61
# gray leaf spot              60
# mosaic virus                58
# tungro                      57
# leaf blight                 56
# mango weevil                55
# Name: count, dtype: int64

# ==================================================
# CATEGORY
# ==================================================
# category
# disease               9652
# healthy               2667
# senescence             267
# natural_senescence      14
# Name: count, dtype: int64

# ==================================================
# SEVERITY
# ==================================================
# severity
# UNKNOWN     6364
# MODERATE    3069
# SEVERE      2164
# MILD         650
# HEALTHY      353
# Name: count, dtype: int64

# ==================================================
# DATASET_SOURCE
# ==================================================
# dataset_source
# PlantVQA           8402
# PlantVillageVQA    4198
# Name: count, dtype: int64


# Split Dataset

import os

print(os.listdir("/content/drive/MyDrive/PlantExpertVQA/data"))

"""
PlantExpertVQA subsetting - replicating the paper's method.

PAPER'S METHOD (Sakib et al., Scientific Data):
  "Training was conducted on a 500-image subset (2,337 QA pairs) of the
   PlantExpertVQA training split, stratified across question category,
   source, crop, and disease condition to mirror the evaluation
   distribution and verified to be image-disjoint from the test set."

Implemented as:
  1. PROPORTIONAL allocation  -> mirrors the evaluation distribution.
     Each (crop, disease, source) stratum keeps its original share.
  2. LARGEST REMAINDER METHOD -> budget is hit exactly, and rounding
     residue goes to the strata most deserving of it (largest fractional
     part) instead of being scattered arbitrarily.
  3. FLOOR = 1                -> guarantees no stratum vanishes. This is the
     ONLY deviation from pure proportionality; it is documented and its
     magnitude is reported so you can state it in your methods section.
  4. IMAGE-LEVEL sampling     -> all QA pairs of a chosen image travel with
     it. Splits stay image-disjoint. No visual leakage.
  5. VERIFICATION            -> question_category and cognitive_level
     distributions are compared against the parent split; disjointness
     from validation and test is asserted.

Outputs:
  - train_<N>.csv
  - needed_images_<N>.csv

The original validation and test splits are kept unchanged and reused directly.
"""

import os
import pandas as pd

# ----------------------------- CONFIG -----------------------------
DATA_DIR = "/content/drive/MyDrive/PlantExpertVQA/data"
OUT_DIR = "/content/drive/MyDrive/PlantExpertVQA/data"
SEED = 42

# Ladder. 500 replicates the paper; 12000 is the target run.
TRAIN_BUDGETS = [500, 12600]


# Paper's stratification keys that exist at image level.
# 'question_category' is QA-level and is VERIFIED afterwards, not sampled on.
STRAT_KEYS = ["crop", "disease", "dataset_source"]

FLOOR = 1   # guarantee every stratum survives

FILES = {"train": "train.csv", "val": "val.csv", "test": "test.csv"}
# ------------------------------------------------------------------


def load(name):
    p = os.path.join(DATA_DIR, FILES[name])
    df = pd.read_csv(p, low_memory=False)
    missing = [c for c in STRAT_KEYS if c not in df.columns]
    if missing:
        raise ValueError(f"{p} missing stratification columns: {missing}")
    return df


def image_table(df):
    """One row per image carrying its stratum labels."""
    return (df[["image_id"] + STRAT_KEYS]
            .drop_duplicates(subset="image_id")
            .reset_index(drop=True))


def largest_remainder_allocate(strata_sizes, budget, floor):
    """
    Proportional allocation with the largest remainder method.

    strata_sizes: dict {stratum_key: n_available_images}
    Returns dict {stratum_key: n_to_sample}.

    Why largest remainder: naive round() does not sum to the budget.
    LRM assigns floor(quota) to everyone, then distributes the leftover
    seats one at a time to the strata with the largest fractional
    remainders. This is the standard apportionment method and it keeps the
    result as close to exactly proportional as integers allow.
    """
    total = sum(strata_sizes.values())
    quotas = {k: budget * n / total for k, n in strata_sizes.items()}

    alloc = {}
    for k, q in quotas.items():
        base = int(q)                       # floor of the quota
        base = max(base, floor)             # guarantee presence
        alloc[k] = min(base, strata_sizes[k])  # cannot exceed availability

    # distribute or reclaim seats to hit the budget exactly
    remainders = sorted(quotas.items(), key=lambda kv: kv[1] - int(kv[1]),
                        reverse=True)
    order = [k for k, _ in remainders]

    used = sum(alloc.values())
    i = 0
    guard = 0
    while used < budget and guard < 100000:
        k = order[i % len(order)]
        if alloc[k] < strata_sizes[k]:
            alloc[k] += 1
            used += 1
        i += 1
        guard += 1

    # if the floor pushed us over budget, trim from the largest strata first
    if used > budget:
        big_first = sorted(alloc, key=lambda k: strata_sizes[k], reverse=True)
        i = 0
        guard = 0
        while used > budget and guard < 100000:
            k = big_first[i % len(big_first)]
            if alloc[k] > floor:
                alloc[k] -= 1
                used -= 1
            i += 1
            guard += 1

    return alloc


def sample_images(df, budget, seed, floor=FLOOR):
    """Proportional stratified sample of IMAGES; returns full QA rows."""
    imgs = image_table(df)
    if budget >= len(imgs):
        print(f"  budget {budget} >= available {len(imgs)}; keeping all")
        return df.copy()

    groups = imgs.groupby(STRAT_KEYS, dropna=False)["image_id"].apply(list)
    sizes = {k: len(v) for k, v in groups.items()}
    alloc = largest_remainder_allocate(sizes, budget, floor)

    chosen = []
    s = seed
    for k, ids in groups.items():
        n = alloc[k]
        if n > 0:
            chosen.extend(pd.Series(ids).sample(n=n, random_state=s).tolist())
        s += 1

    return df[df["image_id"].isin(set(chosen))].copy()


def distribution_drift(parent, subset, col):
    """Max absolute difference in category share. Lower = better mirror."""
    a = parent[col].value_counts(normalize=True)
    b = subset[col].value_counts(normalize=True)
    return (b - a).abs().reindex(a.index).fillna(a).max()


def report(parent, subset, label):
    n_img_p = parent["image_id"].nunique()
    n_img_s = subset["image_id"].nunique()
    print(f"\n--- {label} ---")
    print(f"  images   {n_img_p:>7} -> {n_img_s:>6}")
    print(f"  QA pairs {len(parent):>7} -> {len(subset):>6} "
          f"({len(subset)/max(1,n_img_s):.2f} QA/image)")
    print(f"  crops    {parent['crop'].nunique():>3} -> {subset['crop'].nunique()}")
    print(f"  diseases {parent['disease'].nunique():>3} -> {subset['disease'].nunique()}")
    combos_p = parent.groupby(['crop', 'disease']).ngroups
    combos_s = subset.groupby(['crop', 'disease']).ngroups
    print(f"  crop x disease combos {combos_p} -> {combos_s}")
    for col in ["question_category", "cognitive_level", "crop", "dataset_source"]:
        if col in parent.columns:
            d = distribution_drift(parent, subset, col)
            flag = "OK" if d < 0.03 else ("acceptable" if d < 0.06 else "CHECK")
            print(f"  mirror drift [{col:<18}] {d:.4f}  {flag}")


def main():
    tr = load("train")
    va = load("val")
    te = load("test")
    test_ids = set(te["image_id"])
    val_ids_all = set(va["image_id"])

    for budget in TRAIN_BUDGETS:
        print("\n" + "=" * 62)
        print(f"BUILDING SUBSET: {budget} training images")
        print("=" * 62)

        tr_sub = sample_images(tr, budget, SEED)
        report(tr, tr_sub, f"TRAIN @ {budget}")

        va_sub = va.copy()

        print("\n--- VALIDATION (FULL) ---")
        print(f"  images   {va['image_id'].nunique()}")
        print(f"  QA pairs {len(va)}")

        # --- assertions the paper explicitly claims: image-disjoint ---
        tr_ids = set(tr_sub["image_id"])
        va_ids = set(va_sub["image_id"])
        assert not (tr_ids & test_ids), "LEAK: train subset overlaps TEST"
        assert not (va_ids & test_ids), "LEAK: val subset overlaps TEST"
        assert not (tr_ids & val_ids_all), "LEAK: train subset overlaps VAL"
        print("\n  image-disjoint from test and val: VERIFIED")

        p1 = os.path.join(OUT_DIR, f"train_{budget}.csv")
        tr_sub.to_csv(p1, index=False)
        print(f"  wrote {p1}")


if __name__ == "__main__":
    main()




# ==============================================================
# BUILDING SUBSET: 500 training images
# ==============================================================

# --- TRAIN @ 500 ---
#   images    105586 ->    500
#   QA pairs  535881 ->   2359 (4.72 QA/image)
#   crops     38 -> 38
#   diseases  94 -> 94
#   crop x disease combos 329 -> 247
#   mirror drift [question_category ] 0.0141  OK
#   mirror drift [cognitive_level   ] 0.0276  OK
#   mirror drift [crop              ] 0.0308  acceptable
#   mirror drift [dataset_source    ] 0.0286  OK

# --- VALIDATION (FULL) ---
#   images   15080
#   QA pairs 76384

#   image-disjoint from test and val: VERIFIED
#   wrote /content/drive/MyDrive/PlantExpertVQA/data/train_500.csv
#   images to extract: 15580

# ==============================================================
# BUILDING SUBSET: 12600 training images
# ==============================================================

# --- TRAIN @ 12600 ---
#   images    105586 ->  12600
#   QA pairs  535881 ->  63789 (5.06 QA/image)
#   crops     38 -> 38
#   diseases  94 -> 94
#   crop x disease combos 329 -> 288
#   mirror drift [question_category ] 0.0004  OK
#   mirror drift [cognitive_level   ] 0.0009  OK
#   mirror drift [crop              ] 0.0011  OK
#   mirror drift [dataset_source    ] 0.0001  OK

# --- VALIDATION (FULL) ---
#   images   15080
#   QA pairs 76384

#   image-disjoint from test and val: VERIFIED
#   wrote /content/drive/MyDrive/PlantExpertVQA/data/train_12600.csv
#   images to extract: 27680