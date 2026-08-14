"""Stage B — Table Extraction Post-Processing (null-safe helpers)."""

import logging

logger = logging.getLogger(__name__)


def _safe_num(val):
    if val is None:
        return None
    if isinstance(val, (int, float)):
        return val
    try:
        s = str(val).strip().replace(",", "")
        if "." in s:
            return float(s)
        return int(s)
    except (ValueError, TypeError):
        return None


class TableExtractor:
    """Transforms Lift's flat extraction into typed row dicts.

    Note: InvoiceAssembler now handles the full output mapping.
    These methods are retained for backwards compatibility and testing.
    """

    @staticmethod
    def to_rows(extraction_dict):
        if not isinstance(extraction_dict, dict):
            return []
        raw_items = extraction_dict.get("line_items") or []
        if not isinstance(raw_items, list):
            return []
        rows = []
        for idx, item in enumerate(raw_items):
            if not isinstance(item, dict):
                continue
            row = {
                "sr_no": item.get("sr_no", idx + 1),
                "description": item.get("description", ""),
                "hsn_code": item.get("hsn_code", ""),
                "quantity": _safe_num(item.get("quantity")),
                "unit": item.get("unit", ""),
                "rate": _safe_num(item.get("rate")),
                "discount": _safe_num(item.get("discount", 0)),
                "taxable_value": _safe_num(item.get("taxable_value")),
            }
            rows.append(row)
        return rows

    @staticmethod
    def tax_breakdown(extraction_dict):
        if not isinstance(extraction_dict, dict):
            return {}
        ts = extraction_dict.get("tax_summary") or {}
        return {
            "cgst": ts.get("cgst") or [],
            "sgst": ts.get("sgst") or [],
            "igst": ts.get("igst") or [],
            "total_taxable_value": _safe_num(ts.get("total_taxable_value")),
        }

    @staticmethod
    def totals(extraction_dict):
        if not isinstance(extraction_dict, dict):
            return {}
        t = extraction_dict.get("totals") or {}
        return {
            "total_before_tax": _safe_num(t.get("total_before_tax")),
            "total_tax_amount": _safe_num(t.get("total_tax_amount")),
            "round_off": _safe_num(t.get("round_off", 0)),
            "grand_total": _safe_num(t.get("grand_total")),
        }

    @staticmethod
    def bank_details(extraction_dict):
        if not isinstance(extraction_dict, dict):
            return {}
        bd = extraction_dict.get("bank_details") or {}
        return {
            "bank_name": bd.get("bank_name"),
            "account_number": bd.get("account_number"),
            "ifsc_code": bd.get("ifsc_code"),
            "branch": bd.get("branch"),
        }
