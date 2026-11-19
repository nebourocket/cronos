"""犬-ヒト インタラクション特徴量 (interaction.xlsx) の成功 / 失敗の群間検定です。

検定のしかた (Mann-Whitney U・BH 法・Cliff の δ) と Excel の書き方は
``test_movella.py`` と同じものを使い、ここでは入力シートと特徴量の選び方だけを決めます。

入力: data/output/interaction.xlsx の ``features`` シート
      (feature_extractor_interaction.py の出力。1 行 = セッション × フェーズ。
       ``result`` は 0 = 失敗, 1 = 成功)
出力: data/output/test_interaction.xlsx
      (区分ごとのシート interaction_all / phase1 / phase2 / phase3 / phase2_3 と Master)

表示名は interaction.xlsx の ``dictionary`` シートの説明を使います。

実行例:
    python3 dev/cronos/scripts/test_interaction.py
"""

from pathlib import Path

import openpyxl

import test_movella as shared

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "data" / "output"

shared.INPUT_EXCEL = OUTPUT_DIR / "interaction.xlsx"
shared.OUTPUT_EXCEL = OUTPUT_DIR / "test_interaction.xlsx"
shared.INPUT_SHEET_NAMES = ["features"]
shared.REQUIRED_META_COLUMNS = {
	"session",
	"phase",
	"result",
}
shared.SHEET_PREFIX = "interaction_"
shared.CATEGORY_LABEL = "Dog_Human_Interaction"
# 試行の長さで調整した検定 (p_LRT_logdur) も出す (test_movella.duration_adjusted_p)
shared.DURATION_ADJUST = True

# 特徴量ではない列です (名前は小文字に直した後のもの)。
NON_FEATURE_COLUMNS = {
	"session",
	"phase",
	"result",
	"result_raw",
	"eat",
	"dog_derection",
	"participant_derection",
	"breed",
	"dog_name",
	"duration_sec",
	# フェーズ開始からの経過時間（試行が終わると打ち切られ，試行時間に関係する）は検定しない
	"first_near_par_sec",
	"first_contact_par_sec",
	"ts_dog_first_lateral_exit_sec",
}
# 品質確認のための列 (検出率・計算に使えた数) は検定しません。
QC_SUFFIXES = (
	"_visible_ratio",
	"_n_events",
	"_n_windows",
)


def select_interaction_feature_columns(headers: list[str]) -> list[tuple[int, str]]:
	"""検定する特徴量の列を選びます。メタ情報・品質確認の列は除きます。"""
	return [
		(index, header)
		for index, header in enumerate(headers)
		if header
		and header not in NON_FEATURE_COLUMNS
		and not header.endswith(QC_SUFFIXES)
	]


def load_descriptions(path: Path) -> dict[str, str]:
	"""dictionary シートから「特徴量名 → 説明 (単位)」を読みます。無ければ空です。"""
	if not path.exists():
		return {}
	workbook = openpyxl.load_workbook(path, read_only=True, data_only=True)
	if "dictionary" not in workbook.sheetnames:
		workbook.close()
		return {}
	rows = list(workbook["dictionary"].iter_rows(values_only=True))
	workbook.close()
	descriptions = {}
	for name, text, unit in (row[:3] for row in rows[1:] if row and row[0]):
		descriptions[str(name).strip().lower()] = f"{text} ({unit})" if unit else str(text)
	return descriptions


DESCRIPTIONS = load_descriptions(shared.INPUT_EXCEL)


def interaction_feature_label(feature: str) -> str:
	"""Excel に表示する日本語の名前です。dictionary の説明があればそれを使います。"""
	return f"犬-ヒト・{DESCRIPTIONS.get(feature, feature)}"


shared.select_feature_columns = select_interaction_feature_columns
shared.feature_label = interaction_feature_label


def run() -> None:
	"""interaction.xlsx の特徴量を区分ごとに検定し、test_interaction.xlsx に書きます。"""
	print("=" * 72)
	print("Dog-human interaction statistical analysis")
	print("=" * 72)
	print(f"Input : {shared.INPUT_EXCEL}")
	print(f"Output: {shared.OUTPUT_EXCEL}")
	print()

	input_tables = shared.load_input_tables(shared.INPUT_EXCEL)
	headers = shared.validate_sheet_headers(input_tables)
	feature_columns = shared.select_feature_columns(headers)
	shared.validate_feature_columns(feature_columns)

	print(f"Loaded sheets: {', '.join(input_tables.keys())}")
	print(f"Detected interaction features: {len(feature_columns)}")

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
			labels = [shared.normalize_result(row[result_index]) for row in valid_rows]
			labels_int = [int(label) for label in labels if label is not None]
			sheet_name = f"{shared.SHEET_PREFIX}{condition.replace(',', '_')}"

			print(
				f"[{sheet_name}] rows={len(valid_rows)}, "
				f"success={labels_int.count(1)}, "
				f"failure={labels_int.count(0)}"
			)

			durations = shared.row_durations(input_headers, valid_rows)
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
						durations=durations,
					)
				)

			shared.attach_fdr_columns(rows)
			shared.write_individual_sheet(workbook, sheet_name, rows, output_columns)

	shared.add_master_sheet(workbook, output_columns)
	shared.OUTPUT_EXCEL.parent.mkdir(parents=True, exist_ok=True)
	workbook.save(shared.OUTPUT_EXCEL)
	workbook.close()

	print("=" * 72)
	print(f"Saved: {shared.OUTPUT_EXCEL}")
	print("=" * 72)


if __name__ == "__main__":
	run()
