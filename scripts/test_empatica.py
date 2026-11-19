"""Empatica特徴量に対する0/1群間統計検定。

検定ロジックとExcel出力は ``test_movella.py`` と共有し、
Empatica固有の入力シート・特徴量選択・表示ラベルだけを設定する。
既存の ``statistical_tests.xlsx`` は保持したまま、Empatica用シートを追記する。
"""

from pathlib import Path

import test_movella as shared


BASE_DIR = Path(__file__).resolve().parent.parent

shared.INPUT_EXCEL = BASE_DIR / "data/output/empatica.xlsx"
shared.OUTPUT_EXCEL = BASE_DIR / "data/output/test_empatica.xlsx"
shared.INPUT_SHEET_NAMES = ["empatica"]
shared.REQUIRED_META_COLUMNS = {
	"session",
	"phase",
	"result",
}
shared.SHEET_PREFIX = "empatica_"
shared.CATEGORY_LABEL = "Human_Empatica_EmbracePlus"


def select_empatica_feature_columns(headers: list[str]) -> list[tuple[int, str]]:
	"""Select numeric Empatica sensor features and exclude row metadata."""
	return [
		(index, header)
		for index, header in enumerate(headers)
		if header.startswith("human_")
	]


def empatica_feature_label(feature: str) -> str:
	"""Convert an Empatica feature name into a compact Japanese label."""
	parts = feature.strip().lower().split("__")
	if not parts or not parts[0].startswith("human_"):
		return feature

	modality = {
		"human_acc": "人Empatica・加速度",
		"human_bvp": "人Empatica・BVP",
		"human_hr": "人Empatica・心拍数",
		"human_ibi": "人Empatica・IBI",
		"human_hrv": "人Empatica・HRV",
		"human_eda": "人Empatica・EDA",
		"human_temp": "人Empatica・皮膚温",
		"human_steps": "人Empatica・歩数",
		"human_multi": "人Empatica・センサ間特徴",
		"human_window": "人Empatica・窓特徴",
	}

	prefix = parts[0]
	label = modality.get(prefix, "人Empatica")
	suffix = "・".join(parts[1:]).replace("_", " ")
	return f"{label}・{suffix}" if suffix else label


shared.select_feature_columns = select_empatica_feature_columns
# 試行時間に関係する列は検定しない（2026-10-10, test_movella.is_time_feature）
shared.select_feature_columns = shared.without_time_features(shared.select_feature_columns)
shared.feature_label = empatica_feature_label


def run() -> None:
	"""Run Empatica tests and append Empatica sheets to the shared workbook."""
	print("=" * 72)
	print("Human Empatica statistical analysis")
	print("=" * 72)
	print(f"Input : {shared.INPUT_EXCEL}")
	print(f"Output: {shared.OUTPUT_EXCEL}")
	print()

	input_tables = shared.load_input_tables(shared.INPUT_EXCEL)
	headers = shared.validate_sheet_headers(input_tables)
	feature_columns = shared.select_feature_columns(headers)
	shared.validate_feature_columns(feature_columns)

	print(f"Loaded sheets: {', '.join(input_tables.keys())}")
	print(f"Detected Empatica features: {len(feature_columns)}")

	workbook = shared.open_or_create_workbook(shared.OUTPUT_EXCEL)
	output_columns = shared.build_output_columns()
	result_index = headers.index(shared.RESULT_COLUMN)

	for input_sheet_name, (input_headers, data_rows) in input_tables.items():
		for condition in shared.ANALYSIS_SHEETS:
			valid_rows = shared.filter_rows_by_condition(
				input_headers,
				data_rows,
				condition,
			)
			labels = [
				shared.normalize_result(row[result_index])
				for row in valid_rows
			]
			labels_int = [int(label) for label in labels if label is not None]
			sheet_name = f"{shared.SHEET_PREFIX}{condition.replace(',', '_')}"

			print(
				f"[{sheet_name}] rows={len(valid_rows)}, "
				f"success={labels_int.count(1)}, "
				f"failure={labels_int.count(0)}"
			)

			rows = []
			for index, feature in feature_columns:
				values = [row[index] for row in valid_rows]
				rows.append(
					shared.build_full_row(
						feature,
						values,
						labels_int,
						len(valid_rows),
						phase_label=condition,
						modality_label=input_sheet_name,
					)
				)

			shared.attach_fdr_columns(rows)
			shared.write_individual_sheet(
				workbook,
				sheet_name,
				rows,
				output_columns,
			)

	shared.add_master_sheet(workbook, output_columns)
	shared.OUTPUT_EXCEL.parent.mkdir(parents=True, exist_ok=True)
	workbook.save(shared.OUTPUT_EXCEL)
	workbook.close()

	print("=" * 72)
	print(f"Saved: {shared.OUTPUT_EXCEL}")
	print("=" * 72)


if __name__ == "__main__":
	run()
