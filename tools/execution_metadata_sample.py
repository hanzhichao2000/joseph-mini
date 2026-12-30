"""Emit offline preflight observations using an explicitly supplied source identity."""

import argparse
import json
from importlib.metadata import version
from types import SimpleNamespace

from joseph_trading_gw_bar import BarGateway

from joseph_mini.execution_metadata import observe_preflight

parser = argparse.ArgumentParser()
parser.add_argument("--repository", required=True)
parser.add_argument("--commit", required=True)
parser.add_argument("--version", required=True)
args = parser.parse_args()
source = {
    "domain": "mini",
    "repository": args.repository,
    "commit": args.commit,
    "version": args.version,
    "schema_version": "1.0",
}
session = SimpleNamespace(
    supports_linked_open=lambda: True,
    submit_linked_open=lambda: None,
    supports_purchase_review=lambda: True,
    estimate_opening_fee=lambda **_: 0,
)
common = {
    "source": source,
    "factory": BarGateway,
    "gateway": "bar",
    "gateway_version": version("joseph-trading-gw-bar"),
    "declared_capabilities": ("future-bar",),
    "required_capabilities": ("future-bar",),
}
documents = [
    observe_preflight(
        **common,
        bar_class="daily",
        fill_timing="next_open",
        session=session,
        require_linked_open=True,
        require_opening_fee=True,
    ),
    observe_preflight(**common, bar_class="minute", fill_timing="next_close"),
]
document = {**documents[0], "records": [record for doc in documents for record in doc["records"]]}
print(json.dumps(document, indent=2, sort_keys=True))
