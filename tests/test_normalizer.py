
from src.preprocessing.normalizer import (
    classify_message_type,
    detect_edited_message,
    clean_message,
)


def test_classify_regular_message():
    assert classify_message_type(
        "Hello everyone"
    ) == "text"


def test_classify_system_information():
    assert classify_message_type(
        "Group created by Amina Yusuf"
    ) == "system_information"


def test_classify_media_placeholder():
    assert classify_message_type(
        "<Media omitted>"
    ) == "media_placeholder"


def test_detect_edited_message():
    message = "Meeting confirmed <This message was edited>"

    assert detect_edited_message(message) is True


def test_clean_edited_message():
    message = "Meeting confirmed <This message was edited>"

    assert clean_message(message) == "Meeting confirmed"


def test_none_message():
    assert classify_message_type(None) == "unknown"
