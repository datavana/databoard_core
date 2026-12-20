import logging
import os
import hashlib
import pandas as pd

logger = logging.getLogger(__name__)


def download_url(url, max_bytes=10 * 1024 * 1024, timeout=5):
    """
    Download a URL and return its content.

    :param url: The http(s) URL to download.
    :param max_bytes: The maximum number of bytes to accept (default 10 MB).
    :param timeout: The maximum time in seconds the download may take (default 5).
    :return: The downloaded content as bytes.
    :raises ValueError: If the download fails, times out or exceeds max_bytes.
    """
    import time
    import urllib.request

    data = bytearray()
    start = time.monotonic()
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            while True:
                if time.monotonic() - start > timeout:
                    raise ValueError(f"Download from '{url}' timed out after {timeout} seconds")
                chunk = response.read(65536)
                if not chunk:
                    break
                data.extend(chunk)
                if len(data) > max_bytes:
                    raise ValueError(f"Download from '{url}' exceeds {max_bytes} bytes")
    except ValueError as error:
        logger.warning("Image download failed: %s", error)
        raise
    except Exception as error:
        logger.warning("Image download failed for '%s': %s", url, error)
        raise ValueError(f"Cannot download '{url}': {error}") from error
    return bytes(data)

def hash(*args):
    combined = ''.join(args)
    return hashlib.sha256(combined.encode('utf-8')).hexdigest()

def read_table(filepath):
    """
    Load a CSV or Excel file into a df, depending on the file extension

    :param filepath:
    :return:
    """
    _, file_extension = os.path.splitext(filepath)
    if file_extension == '.csv':
        df = pd.read_csv(filepath, encoding='utf-8')
    elif file_extension in ['.xls', '.xlsx']:
        df = pd.read_excel(filepath)
    else:
        raise ValueError("Unsupported file format")

    return df

def write_table(df, filepath):
    """
    Write a df into a CSV or Excel file, depending on the file extension

    :param filepath:
    :return:
    """
    _, file_extension = os.path.splitext(filepath)
    if file_extension == '.csv':
        df.to_csv(filepath, index=False, encoding='utf-8')
    elif file_extension in ['.xls', '.xlsx']:
        df.to_excel(filepath, index=False)
    else:
        raise ValueError("Unsupported file format")

    return df

def clean_name(value):
    value = value.strip().lower()
    return value.replace(' ', '_').replace('.', '-')

def extract_value(data, path, default=None):
    """Safely read a nested value using dot notation.

    Example: get_nested(d, "a.b.c", default=0)
    """
    keys = path.split(".")
    for key in keys:
        if isinstance(data, dict):
            data = data.get(key, default)
        else:
            return default
        if data is default:
            return default
    return data