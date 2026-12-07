import re

from matplotlib import lines

MESSAGE_PATTERN = re.compile(
    r"^(?P<date>\d{1,2}/\d{1,2}/\d{2,4}),\s*"
    r"(?P<time>\d{1,2}:\d{2}(?:\s?[APap][Mm])?)"
    r"\s+-\s+"
    r"(?P<content>.*)$"
)


from pathlib import Path
from datetime import datetime
import re
import polars as pl


MESSAGE_PATTERN = re.compile(
    r"^(?P<date>\d{1,2}/\d{1,2}/\d{2,4}),\s*"
    r"(?P<time>\d{1,2}:\d{2}(?:\s?[APap][Mm])?)"
    r"\s+-\s+"
    r"(?P<content>.*)$"
)

EDITED_PATTERN = re.compile(
    r"\s*<This message was edited>\s*$"
)

SYSTEM_EVENTS = (
    "created group",
    "joined using this group's invite link",
    "joined using a group link",
    "left",
    "removed",
    "added",
    "changed the group",
)


def parse_timestamp(date, time):
    formats = [
        "%d/%m/%Y %H:%M",
        "%d/%m/%y %H:%M",
        "%d/%m/%Y %I:%M %p",
        "%d/%m/%y %I:%M %p",
    ]

    for fmt in formats:
        try:
            return datetime.strptime(f"{date} {time}", fmt)
        except ValueError:
            continue

    return None



def extract_known_senders(lines):
    """
    Identify participant names from messages that contain
    the standard ': ' sender/message separator.
    """
    known_senders = set()

    for line in lines:
        match = MESSAGE_PATTERN.match(line)

        if not match:
            continue

        content = match.group("content")
        sender, separator, _ = content.partition(": ")

        if separator and sender.strip():
            known_senders.add(sender.strip())

    return sorted(known_senders, key=len, reverse=True)


def parse_sender_and_message(content, known_senders):
    """
    Extract sender and message using the standard separator
    or a recognised sender prefix.
    """

    # Standard WhatsApp sender/message separator
    sender, separator, message = content.partition(": ")

    if separator:
        return sender.strip(), message

    # Fallback: match a known sender at the beginning
    # of the message content.
    for known_sender in known_senders:
        prefix = known_sender + " "

        if content.startswith(prefix):
            return known_sender, content[len(prefix):]

    # Preserve content if sender cannot be identified safely.
    return None, content



def parse_whatsapp_txt(file_path):

    file_path = Path(file_path)

    records = []
    current_message = None

    lines = file_path.read_text(
    encoding="utf-8-sig",
    errors="replace"
    ).splitlines()

    known_senders = extract_known_senders(lines)

    print("Known senders:", known_senders)

    print(
        "Daniel test:",
        parse_sender_and_message(
            "Daniel Okafor Glad to be here. Looking forward to working with you all.",
            known_senders
        )
    )

    print(
        "Chika test:",
        parse_sender_and_message(
            "Chika Nwosu The updated definition is much clearer now.",
            known_senders
        )
    )

    for line_number, line in enumerate(lines, start=1):

            line = line.rstrip("\r\n")

            match = MESSAGE_PATTERN.match(line)

            if match:

                # Save the previous message
                if current_message is not None:
                    records.append(current_message)

                date = match.group("date")
                time = match.group("time")
                content = match.group("content")

                timestamp = parse_timestamp(date, time)

                sender, message = parse_sender_and_message(
                content,
                known_senders
                )

                current_message = {
                    "message_id": len(records) + 1,
                    "timestamp": timestamp,
                    "sender": sender,
                    "message": message,
                    "message_type": "text",
                    "is_edited": False,
                    "source_line": line_number,
                    "parse_status": (
                        "success" if timestamp and sender
                        else "sender_unresolved"
                    )
                }

            elif current_message is not None:

                # Continuation of the previous message
                current_message["message"] += "\n" + line

    # Save the final message
    if current_message is not None:
        records.append(current_message)

    return records


def create_dataframe(records):

    df = pl.DataFrame(records)

    # Identify edited messages
    df = df.with_columns(
        pl.col("message")
        .str.contains(EDITED_PATTERN.pattern)
        .alias("is_edited")
    )

    # Remove the edited marker from the clean message
    df = df.with_columns(
        pl.col("message")
        .str.replace(EDITED_PATTERN.pattern, "")
        .alias("message")
    )

    # Identify omitted media
    df = df.with_columns(
        pl.when(
            pl.col("message").str.contains(
                r"<Media omitted>"
            )
        )
        .then(pl.lit("media_placeholder"))
        .otherwise(pl.col("message_type"))
        .alias("message_type")
    )

    return df


if __name__ == "__main__":

    records = parse_whatsapp_txt(
        r"C:\Users\Ayobami Adeyemo\Downloads\RAG_Project\group_recall\group-recall\data\synthetic\group_recall_synthetic_whatsapp_chat.txt"
    )

    df = create_dataframe(records)

    print(df)

    df.write_csv(
        r"C:\Users\Ayobami Adeyemo\Downloads\RAG_Project\group_recall\group-recall\data\processed\whatsapp_messages.csv"
    )

    print(f"Successfully parsed {df.height} messages.")
