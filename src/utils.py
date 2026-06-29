import os


def create_output_directory():
    """
    Create outputs directory if it doesn't exist.
    """
    os.makedirs("outputs", exist_ok=True)


def print_heading(title):
    """
    Print formatted headings in the console.
    """
    print("\n")
    print("=" * 60)
    print(title)
    print("=" * 60)