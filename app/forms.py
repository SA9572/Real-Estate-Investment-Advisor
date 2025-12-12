# app/forms.py
from __future__ import annotations

from typing import Tuple, Dict, List, Any

def _coerce_number(value: str):
    """
    Try to coerce a string to int or float. Return original string if coercion fails.
    """
    if value is None:
        return None
    value = value.strip()
    if value == "":
        return None
    # try int
    try:
        iv = int(value)
        return iv
    except Exception:
        pass
    # try float
    try:
        fv = float(value)
        return fv
    except Exception:
        pass
    # boolean-like
    low = value.lower()
    if low in ("yes", "true", "y", "1"):
        return True
    if low in ("no", "false", "n", "0"):
        return False
    return value


def parse_property_form(form) -> Tuple[Dict[str, Any], List[str]]:
    """
    Parse incoming request.form and return a cleaned dictionary suitable
    for predict_single_input along with a list of validation errors.

    This is simple and conservative: it attempts type coercion for numeric-looking fields.
    You can extend this to add more validation rules or required fields.
    """
    errors = []
    data: Dict[str, Any] = {}

    # common expected keys - adapt to your dataset columns
    expected = [
        "City",
        "Price_in_Lakhs",
        "Size_in_SqFt",
        "BHK",
        "Amenities",
        "Nearby_Schools",
        "Nearby_Hospitals",
        "Year_Built",
        "Property_Type",
        "Parking",
        "Security",
        "Availability_Status",
    ]

    for key in expected:
        val = form.get(key)
        if val is None:
            # Accept missing values — model pipeline should handle them where possible
            continue
        # amenity string leave as-is; others try to coerce numbers/booleans
        if key == "Amenities":
            data[key] = val.strip()
        else:
            data[key] = _coerce_number(val)

    # Basic validation example
    if ("Price_in_Lakhs" not in data or data.get("Price_in_Lakhs") is None) and ("Price" not in data):
        errors.append("Please provide a price (Price_in_Lakhs).")

    return data, errors
