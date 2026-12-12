from pathlib import Path
import pandas as pd
import re
import unicodedata

# File paths
TRADE_DIR = Path("data/silver/trade_blocs")

COUNTRY_FILE = Path(
"data/reference/country_codes_V202601.csv"
)

OUTPUT_FILE = TRADE_DIR / "trade_bloc_membership.csv"

# Load BACI country reference
countries = pd.read_csv(COUNTRY_FILE)

# Exclude historical country codes
historical_codes = [58, 280, 736]

countries = countries[
    ~countries["country_code"].isin(historical_codes)
].copy()

# Ensure ISO3 country codes are unique
assert countries["country_iso3"].is_unique, (
    "Duplicate ISO3 country codes remain"
)

# Standardize country names
def normalize(name):
    name = str(name).strip().lower()
    name = re.sub(r"\[.*?\]", "", name)

    name = unicodedata.normalize("NFKD", name)
    name = "".join(
        c for c in name
        if not unicodedata.combining(c)
    )

    return name.strip()


countries["key"] = countries["country_name"].apply(
normalize
)

# Country name lookup
lookup = dict(
zip(countries["key"], countries["country_iso3"])
)

# Alternative country names
aliases = {
"dr congo": "COD",
"central african republic": "CAF",
"democratic republic of the congo": "COD",
"democratic republic of congo": "COD",
"dr of the congo": "COD",
"republic of the congo": "COG",
"republic of congo": "COG",
"ivory coast": "CIV",
"cote d'ivoire": "CIV",
"cape verde": "CPV",
"cabo verde": "CPV",
"eswatini": "SWZ",
"swaziland": "SWZ",
"tanzania": "TZA",
"the gambia": "GMB",
"gambia": "GMB",
"sao tome and principe": "STP",
"sahrawi arab democratic republic": "ESH"
}

lookup.update(aliases)

# COMESA regional headings
headings = {
"horn of africa countries",
"north african countries",
"indian ocean",
"african great lakes",
"southern africa",
"central africa"
}

records = []
unmatched = []

# Process each trade bloc
for bloc in ["eac", "comesa", "afcfta"]:

    df = pd.read_csv(
    TRADE_DIR / f"{bloc}_raw.csv"
    )

    for _, row in df.iterrows():

        if pd.isna(row["Country"]):
            continue

        country = str(row["Country"]).strip()
        key = normalize(country)

        if not key or key in headings:
            continue

        iso3 = lookup.get(key)

        if iso3 is None:
            unmatched.append((bloc, country))
            continue

        signed = None
        ratified = None
        deposited = None

        if bloc == "afcfta":
            signed = row.get("Signed")
            ratified = row.get("Ratified")
            deposited = row.get("Deposited")

        records.append({
            "country_iso3": iso3,
            "trade_bloc": bloc.upper(),
            "signed": signed,
            "ratified": ratified,
            "deposited": deposited
        })

# Create unified dataset
membership = pd.DataFrame(records)

# Attach BACI country codes and names
membership = membership.merge(
    countries[
        [
            "country_code",
            "country_name",
            "country_iso3"
        ]
    ],
    on="country_iso3",
    how="left",
    validate="many_to_one"
)

membership = membership[
    [
        "country_code",
        "country_name",
        "country_iso3",
        "trade_bloc",
        "signed",
        "ratified",
        "deposited"
    ]
]

# Remove duplicates
membership = membership.drop_duplicates()

membership = membership.sort_values(
    ["trade_bloc", "country_name"]
)

# Save cleaned dataset
membership.to_csv(OUTPUT_FILE, index=False)

# Display results
print("\nTRADE BLOC RECORDS")
print(membership.groupby("trade_bloc").size())

print("\nRWANDA MEMBERSHIP")
print(
    membership[
        membership["country_iso3"] == "RWA"
    ].to_string(index=False)
)

print("\nUNMATCHED COUNTRIES")
print(unmatched)

print("\nMISSING BACI COUNTRY CODES")
print(
    membership[
        membership["country_code"].isna()
    ].to_string(index=False)
)

print("\nOutput:", OUTPUT_FILE)

print("\nTRADE BLOC CLEANING COMPLETED")