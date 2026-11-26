
from pathlib import Path
import re

import polars as pl


# --------------------------------------------------
# 1. Classification patterns
# --------------------------------------------------

SYSTEM_PATTERNS = [
    r"^Group created by ",
    r"^.+ joined using this group's invite link$",
    r"^.+ changed the group description$",
    r"^.+ left$",
    r"^.+ was added$",
    r"^.+ removed .+$",
]

MEDIA_PATTERN = r"<Media omitted>"

EDITED_PATTERN = r"\s*<This message was edited>\s*$"


# --------------------------------------------------
# 2. Message classification
# --------------------------------------------------

def classify_message_type(message):

    if message is None:
        return "unknown"

    message = message.strip()

    # System information
    for pattern in SYSTEM_PATTERNS:
        if re.search(pattern, message, flags=re.IGNORECASE):
            return "system_information"

    # Media placeholder
    if re.search(MEDIA_PATTERN, message, flags=re.IGNORECASE):
        return "media_placeholder"

    return "text"


# --------------------------------------------------
# 3. Edited-message detection
# --------------------------------------------------

def detect_edited_message(message):

    if message is None:
        return False

    # The marker should follow actual message content.
    cleaned = re.sub(EDITED_PATTERN, "", message)

    return cleaned != message and bool(cleaned.strip())


def clean_message(message):

    if message is None:
        return None

    return re.sub(EDITED_PATTERN, "", message).strip()


# --------------------------------------------------
# 4. Normalisation pipeline
# --------------------------------------------------

def normalize_dataframe(df: pl.DataFrame) -> pl.DataFrame:

    # Preserve original message content
    df = df.with_columns(
        pl.col("message").alias("raw_message")
    )

    # Detect edited messages
    df = df.with_columns(
        pl.col("message")
        .map_elements(
            detect_edited_message,
            return_dtype=pl.Boolean
        )
        .alias("is_edited")
    )

    # Clean message text
    df = df.with_columns(
        pl.col("message")
        .map_elements(
            clean_message,
            return_dtype=pl.String
        )
        .alias("message")
    )

    # Classify messages
    df = df.with_columns(
        pl.col("message")
        .map_elements(
            classify_message_type,
            return_dtype=pl.String
        )
        .alias("message_type")
    )

    return df


# --------------------------------------------------
# 5. Run normalisation
# --------------------------------------------------

def main():

    input_path = Path("data/processed/whatsapp_messages.csv")

    output_path = Path(
        "data/processed/whatsapp_messages_normalized.csv"
    )

    df = pl.read_csv(
        input_path,
        try_parse_dates=True
    )

    normalized_df = normalize_dataframe(df)

    normalized_df.write_csv(output_path)

    print("Normalisation completed!")
    print(f"Output saved to: {output_path}")

    print("\nMessage type distribution:")
    print(
        normalized_df.group_by("message_type")
        .agg(pl.len().alias("count"))
        .sort("count", descending=True)
    )

    print("\nParsing status distribution:")
    print(
        normalized_df.group_by("parse_status")
        .agg(pl.len().alias("count"))
    )


if __name__ == "__main__":
    main()
