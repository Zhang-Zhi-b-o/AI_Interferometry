"""⑤ 计算：由两条读数算厚度 → 多轮统计 → 不确定度 → 导出。"""
from __future__ import annotations

import threading
from PySide6.QtWidgets import QDoubleSpinBox, QSpinBox, QTableWidget, QTableWidgetItem, QWidget

from app.core.state import AppState
from app.core.formatting import (
    MAX_THICKNESS_DECIMALS,
    MIN_THICKNESS_DECIMALS,
    format_thickness_mm,
    get_thickness_decimals,
    set_thickness_decimals,
)
from app.ui.pages.base import Page
from app.ui.widgets.common import (
    Card,
    StatusPill,
    form_grid,
    hstack,
    label,
    primary_button,
    secondary_button,
)


class ComputePage(Page):
    key = "compute"
    title = "⑤ 计算厚度"
    hint = "h = (d₂ − d₁) / [20 × (n − 1)]。两条读数可以从「④ 读数」直接取。"

    def __init__(self, ctx, parent: QWidget | None = None) -> None:
        super().__init__(ctx, parent)
        self._rounds: list[dict] = []
        self._last: dict | None = None
        self._unc_report: dict | None = None
        self._report_cancel = threading.Event()
        self._build_single()
        self._build_rounds()
        self._build_uncertainty()
        self._build_export()
        self.add_stretch()
        # 启动时就把配置里的显示精度应用为全局值；之后由「结果小数位」手动改。
        self.precision.valueChanged.connect(lambda _: self._apply_precision(log=True))
        self._apply_precision(log=False)

    # ------------------------------------------------------------------
    def _build_single(self) -> None:
        card = Card("单次测量", "两个 d 是同一次实验里两条中心条纹对应的微分表读数。")
        self.d1 = self._reading_spin()
        self.d2 = self._reading_spin()
        self.n_index = QDoubleSpinBox()
        self.n_index.setDecimals(4)
        self.n_index.setRange(1.0001, 3.0)
        self.n_index.setSingleStep(0.0001)
        self.n_index.setValue(float(self.ctx.config.refractive_index))
        self.precision = QSpinBox()
        self.precision.setRange(MIN_THICKNESS_DECIMALS, MAX_THICKNESS_DECIMALS)
        self.precision.setSuffix(" 位小数")
        self.precision.setToolTip("厚度显示保留几位小数（0～6）；只影响显示，参与计算与导出的数值不变")
        self.precision.setValue(int(self.ctx.config.get(
            "measurement.thickness_decimals", get_thickness_decimals())))
        card.add(form_grid([("读数 d₁ (mm)", self.d1), ("读数 d₂ (mm)", self.d2),
                            ("折射率 n", self.n_index), ("结果小数位", self.precision)], columns=2))

        self.take_d1 = secondary_button("当前读数 → d₁", lambda: self._take("d1"))
        self.take_d2 = secondary_button("当前读数 → d₂", lambda: self._take("d2"))
        self.calc_button = primary_button("计算厚度", self._calculate)
        card.add(hstack(self.take_d1, self.take_d2, spacing=8))
        card.add(self.calc_button)

        self.thickness_value = label("待计算", name="BigValue")
        self.opd_label = label("", name="Muted", wrap=True)
        card.add(self.thickness_value)
        card.add(self.opd_label)
        self.single_status = StatusPill("等待输入", "idle")
        card.add(self.single_status)
        self.add(card)

    def _build_rounds(self) -> None:
        card = Card("多轮统计", "把每次测得的厚度加进来，自动算均值 / 标准差 / 极值。")
        self.rounds_table = QTableWidget(0, 4)
        self.rounds_table.setHorizontalHeaderLabels(["序号", "厚度 (mm)", "d₁", "d₂"])
        self.rounds_table.verticalHeader().setVisible(False)
        self.rounds_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.rounds_table.setMinimumHeight(200)
        header = self.rounds_table.horizontalHeader()
        header.setStretchLastSection(True)
        card.add(self.rounds_table)
        self.add_round = primary_button("把本次结果加入多轮", self._add_round)
        self.clear_rounds = secondary_button("清空多轮", self._clear_rounds)
        card.add(hstack(self.add_round, self.clear_rounds, spacing=8))
        self.stats_label = label("还没有数据", name="Hint", wrap=True)
        card.add(self.stats_label)
        self.add(card)

    def _build_uncertainty(self) -> None:
        card = Card("不确定度评定", "对多轮厚度序列做 A 类 / B 类评定与 Grubbs 异常值检验。")
        self.unc_button = primary_button("评定不确定度", self._uncertainty)
        card.add(self.unc_button)
        self.unc_label = label("", name="Hint", wrap=True)
        card.add(self.unc_label)
        self.add(card)

    def _build_export(self) -> None:
        card = Card("导出", "文件写到项目下的 exports/ 目录。")
        self.export_csv = secondary_button("导出 CSV", lambda: self._export("csv"))
        self.export_json = secondary_button("导出 JSON", lambda: self._export("json"))
        self.export_md = secondary_button("导出报告 MD", lambda: self._export("md"))
        self.export_docx = primary_button("生成 Word 报告", self._generate_report)
        card.add(hstack(self.export_csv, self.export_json, spacing=8))
        card.add(self.export_md)
        card.add(self.export_docx)
        self.report_status = label("包含测量记录、图表、诊断、时间线及参考资料。", name="Muted", wrap=True)
        card.add(self.report_status)
        self.add(card)

    # ------------------------------------------------------------------
    @staticmethod
    def _reading_spin() -> QDoubleSpinBox:
        spin = QDoubleSpinBox()
        spin.setDecimals(3)
        spin.setRange(0.0, 50.0)
        spin.setSingleStep(0.001)
        spin.setValue(0.0)
        return spin

    def _take(self, which: str) -> None:
        value = self.ctx.state.reading_mm
        if value is None:
            self.ctx.log("没有当前读数，请先到「④ 读数」启动读数")
            return
        (self.d1 if which == "d1" else self.d2).setValue(float(value))
        self.ctx.log(f"已填入 {which} = {value:.3f} mm")

    def _apply_precision(self, *, log: bool) -> None:
        """「结果小数位」变化后重新渲染所有厚度显示（不重算数值）。"""
        applied = set_thickness_decimals(self.precision.value())
        if applied != self.precision.value():  # 越界时把控件夹回来
            self.precision.blockSignals(True)
            self.precision.setValue(applied)
            self.precision.blockSignals(False)
        self._render_single()
        if self._rounds:
            self._refresh_rounds()
        if self._unc_report is not None:
            self._render_uncertainty()
        if log:
            self.ctx.log(f"厚度显示保留 {applied} 位小数；参与计算的仍是完整数值")
        self.ctx.state.refresh()  # 顶栏「玻璃片厚度」卡也按新位数重画

    def _render_single(self) -> None:
        if self._last is None:
            return
        self.thickness_value.setText(f"{format_thickness_mm(self._last['thickness'])} mm")
        self.opd_label.setText(
            f"读数差 |Δ| = {abs(self._last['d2'] - self._last['d1']):.3f} mm   ·   "
            f"n = {self._last['refractive_index']:.4f}")

    def _calculate(self) -> None:
        d1, d2 = float(self.d1.value()), float(self.d2.value())
        if d1 == d2:
            self.single_status.set_state("warn", "两个读数相同，无法计算")
            return
        try:
            self.ctx.compute.refractive_index = float(self.n_index.value())
            thickness = self.ctx.compute.thickness_mm(d1, d2)
        except Exception as exc:
            self.single_status.set_state("error", f"计算失败：{exc}")
            return
        self._last = {"d1": d1, "d2": d2, "thickness": thickness,
                      "refractive_index": float(self.n_index.value())}
        self._render_single()
        self.single_status.set_state("ok", "计算完成")
        self.ctx.state.update(thickness_mm=thickness)
        self.ctx.save_measurement(d1, d2, thickness)
        self.ctx.log(f"厚度 {format_thickness_mm(thickness)} mm")

    def _add_round(self) -> None:
        latest = self.ctx.latest_measurement
        if latest is None:
            self.ctx.log("先算一次厚度再添加")
            return
        if (latest["d1"], latest["d2"], latest["refractive_index"]) != (
                self.d1.value(), self.d2.value(), self.n_index.value()):
            self.ctx.log("输入已改变，请重新计算后添加")
            return
        item = self.ctx.add_measurement()
        self._rounds.append(item)
        self._refresh_rounds()
        self.ctx.log(f"加入第 {len(self._rounds)} 轮：{format_thickness_mm(item['value_mm'])} mm")

    def _clear_rounds(self) -> None:
        self._rounds.clear()
        self.ctx.clear_measurements()
        self._refresh_rounds()

    def _refresh_rounds(self) -> None:
        self.rounds_table.setRowCount(len(self._rounds))
        for row, item in enumerate(self._rounds):
            cells = [str(row + 1), format_thickness_mm(item['value_mm']),
                     f"{item['d1']:.3f}", f"{item['d2']:.3f}"]
            for column, text in enumerate(cells):
                self.rounds_table.setItem(row, column, QTableWidgetItem(text))
        if not self._rounds:
            self.stats_label.setText("还没有数据")
            return
        try:
            stats = self.ctx.compute.statistics([r["value_mm"] for r in self._rounds])
        except Exception as exc:
            self.stats_label.setText(f"统计失败：{exc}")
            return
        if stats["count"] == 1:
            self.stats_label.setText(f"1 轮 · 厚度 {format_thickness_mm(stats['mean'])} mm；至少 2 轮才能评估样本标准差")
            return
        parts = [f"轮数 {stats['count']}",
                 f"均值 {format_thickness_mm(stats['mean'])} mm",
                 f"标准差 {stats['std']:.6f} mm",
                 f"范围 {format_thickness_mm(stats['min'])} ~ {format_thickness_mm(stats['max'])} mm"]
        self.stats_label.setText("   ·   ".join(parts))

    def _uncertainty(self) -> None:
        values = [r["value_mm"] for r in self._rounds]
        if not values:
            self.unc_label.setText("先添加至少一轮厚度数据")
            return
        try:
            self._unc_report = self.ctx.compute.uncertainty(values)
        except Exception as exc:
            self.unc_label.setText(f"评定失败：{exc}")
            return
        self._render_uncertainty()
        self.ctx.log("不确定度评定完成")

    def _render_uncertainty(self) -> None:
        report = self._unc_report
        if not report:
            return
        lines = [f"平均厚度：{format_thickness_mm(report['thickness_mean_mm'])} mm"]
        if report.get("thickness_std_mm") is not None:
            lines.append(f"样本标准差：{report['thickness_std_mm']:.6g} mm")
        lines.append(f"B 类合成标准不确定度：{report['type_b_mm']['total']:.6g} mm")
        for title, key in (("A 类标准不确定度", "type_a_mm"),
                           ("合成标准不确定度", "combined_uc_mm"),
                           ("扩展不确定度", "expanded_U_mm")):
            value = report.get(key)
            if value is not None:
                lines.append(f"{title}：{value:.6g} mm")
        lines.append(f"包含因子 k：{report['coverage_factor']:.6g}")
        lines.extend(report.get("warnings") or [])
        self.unc_label.setText("\n".join(lines))

    def _export(self, kind: str) -> None:
        if not self._rounds:
            self.ctx.log("还没有多轮数据可导出")
            return
        rows = [{"序号": index + 1, "厚度mm": item["value_mm"],
                 "d1_mm": item["d1"], "d2_mm": item["d2"]}
                for index, item in enumerate(self._rounds)]
        try:
            if kind == "csv":
                path = self.ctx.record.export_rows(rows, stem="厚度测量")
            elif kind == "json":
                path = self.ctx.record.export_json(
                    {"rounds": rows,
                     "statistics": self.ctx.compute.statistics(
                         [r["value_mm"] for r in self._rounds])},
                    stem="厚度测量")
            else:
                stats = self.ctx.compute.statistics([r["value_mm"] for r in self._rounds])
                body = "\n".join(
                    f"| {i + 1} | {format_thickness_mm(item['value_mm'])} | {item['d1']:.3f} | {item['d2']:.3f} |"
                    for i, item in enumerate(self._rounds))
                table = ("| 序号 | 厚度 (mm) | d₁ (mm) | d₂ (mm) |\n"
                         "| --- | --- | --- | --- |\n" + body)
                std_text = f"{stats['std']:.6f} mm" if stats["std"] is not None else "样本不足（至少 2 轮）"
                summary = (f"- 轮数：{stats['count']}\n"
                           f"- 均值：{format_thickness_mm(stats['mean'])} mm\n"
                           f"- 标准差：{std_text}\n"
                           f"- 范围：{format_thickness_mm(stats['min'])} ~ {format_thickness_mm(stats['max'])} mm")
                path = self.ctx.record.export_report(
                    title="玻璃片厚度测量报告",
                    sections=[("数据", table), ("统计", summary)],
                    stem="厚度测量报告")
        except Exception as exc:
            self.ctx.log(f"导出失败：{exc}")
            return
        self.ctx.log(f"已导出：{path}")

    def _generate_report(self):
        from app.agent.runtime import make_provider
        from app.services.report import generate_report

        payload = self.ctx.report_snapshot()
        directory = self.ctx.record.out_dir
        self.export_docx.setEnabled(False)
        self._report_cancel = threading.Event()
        cancel_event = self._report_cancel
        self.report_status.setText("正在生成 Word 报告…")

        def done(result):
            self.export_docx.setEnabled(True)
            path = result["paths"]["docx"]
            self.report_status.setText(f"已生成：{path}")
            self.ctx.timeline.add("report_generated", result=result["paths"])
            self.ctx.log(f"已生成 Word / Markdown / JSON：{path}")

        def failed(exc):
            self.export_docx.setEnabled(True)
            self.report_status.setText(f"报告生成失败：{exc}")

        def work():
            provider = None if getattr(self.ctx, "demo_mode", False) else make_provider(self.ctx.config)
            return generate_report(payload, directory, provider=provider, cancel_event=cancel_event)

        self.ctx.run_async(work,
                           on_done=done, on_error=failed, name="report")

    # ------------------------------------------------------------------
    def on_state(self, state: AppState) -> None:
        has_reading = state.reading_mm is not None
        self.take_d1.setEnabled(has_reading)
        self.take_d2.setEnabled(has_reading)
