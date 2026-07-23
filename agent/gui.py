# gui.py
import tkinter as tk
from tkinter import ttk, messagebox, scrolledtext, filedialog
import threading
import logging
import csv
import re
import json
from datetime import datetime
from database import Database
from llm_api import LLMAPI
from dynamic_fewshot import DynamicFewShot
from schema_linker import SchemaLinker
from sql_corrector import SQLCorrector
from prompt_template import PromptTemplate
from clarifier import Clarifier
from config import (
    LLM_PROVIDER, DEEPSEEK_API_KEY, DEEPSEEK_MODEL,
    OLLAMA_MODEL, TEMPERATURE, MAX_TOKENS
)

# ========== 日志重定向到 GUI 文本控件 ==========
class TextHandler(logging.Handler):
    def __init__(self, text_widget):
        super().__init__()
        self.text_widget = text_widget
        self.tag_configs = {
            'INFO': ('black',),
            'WARNING': ('orange',),
            'ERROR': ('red',),
            'DEBUG': ('gray',)
        }

    def emit(self, record):
        msg = self.format(record)
        color = self.tag_configs.get(record.levelname, ('black',))[0]
        # 插入带颜色的文本
        self.text_widget.insert(tk.END, msg + '\n', (record.levelname,))
        self.text_widget.see(tk.END)  # 自动滚动到底部

# ========== 主 GUI 类 ==========
class Text2SQLGUI:
    def __init__(self, root):
        self.root = root
        root.title("NL2SQL 自然语言转SQL智能查询工具")
        root.geometry("1000x720")
        root.minsize(900, 650)

        # 初始化后端组件
        self.db = Database()
        self.llm = LLMAPI()
        self.fewshot = DynamicFewShot()
        self.linker = SchemaLinker(self.db)
        self.corrector = SQLCorrector(self.db, self.llm)
        self.clarifier = Clarifier(self.llm)

        # 历史查询记录（最多10条）
        self.history_queries = []
        self.history_file = "query_history.json"
        self.load_history()

        # 当前使用的模型
        self.current_model = LLM_PROVIDER

        # ---------- 构建界面 ----------
        self.create_widgets()
        self.setup_logging()

        # 初始化状态显示
        self.update_model_status()

        # 绑定快捷键 Ctrl+Enter
        self.root.bind('<Control-Return>', lambda e: self.execute_query())

        # 窗口关闭时保存历史
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

    # ---------- 创建所有控件 ----------
    def create_widgets(self):
        # 主框架（使用网格布局，整体垂直分布）
        main_frame = ttk.Frame(self.root, padding=5)
        main_frame.pack(fill=tk.BOTH, expand=True)

        # 1. 顶部控制栏
        self.create_top_bar(main_frame)

        # 2. 自然语言输入区
        self.create_input_area(main_frame)

        # 3. SQL 展示与操作区
        self.create_sql_area(main_frame)

        # 4. 数据结果展示区（表格）
        self.create_result_area(main_frame)

        # 5. 底部日志调试区（可折叠）
        self.create_log_area(main_frame)

    # ---------- 顶部控制栏 ----------
    def create_top_bar(self, parent):
        top_frame = ttk.Frame(parent)
        top_frame.pack(fill=tk.X, pady=(0,5))

        # 左标题
        title = ttk.Label(top_frame, text="NL2SQL 自然语言转SQL智能查询工具",
                          font=('Microsoft YaHei', 14, 'bold'))
        title.pack(side=tk.LEFT)

        # 右功能按钮组
        btn_frame = ttk.Frame(top_frame)
        btn_frame.pack(side=tk.RIGHT)

        # 按钮列表：文本，命令，颜色（用样式表示）
        buttons = [
            ("清空全部", self.clear_all, '#f0f0f0'),
            ("执行查询", self.execute_query, '#4CAF50'),
            ("导出结果", self.export_csv, '#2196F3'),
            ("重置数据库", self.reset_database, '#FF9800'),
        ]
        for text, cmd, bg in buttons:
            btn = tk.Button(btn_frame, text=text, command=cmd,
                            bg=bg, fg='white', padx=10, pady=2,
                            font=('Microsoft YaHei', 9))
            btn.pack(side=tk.LEFT, padx=2)

        # 模型切换下拉框
        self.model_var = tk.StringVar(value=self.current_model)
        model_menu = ttk.Combobox(btn_frame, textvariable=self.model_var,
                                  values=['ollama', 'deepseek'],
                                  state='readonly', width=10)
        model_menu.pack(side=tk.LEFT, padx=5)
        model_menu.bind('<<ComboboxSelected>>', self.switch_model)

        # 状态显示（右下角）
        self.status_label = ttk.Label(top_frame, text="当前：本地 Ollama 模型",
                                      font=('Microsoft YaHei', 9), foreground='gray')
        self.status_label.pack(side=tk.RIGHT, padx=10)

    # ---------- 输入区 ----------
    def create_input_area(self, parent):
        frame = ttk.LabelFrame(parent, text="自然语言查询需求", padding=5)
        frame.pack(fill=tk.X, pady=5)

        # 输入文本框
        self.input_text = scrolledtext.ScrolledText(frame, height=4,
                                                    font=('Microsoft YaHei', 11))
        self.input_text.pack(fill=tk.X, pady=(0,5))

        # 示例快捷按钮
        examples = [
            "查询所有男生的数学平均分",
            "统计每个学生所有科目总分",
            "查询分数大于 90 分的学生姓名"
        ]
        ex_frame = ttk.Frame(frame)
        ex_frame.pack(fill=tk.X)
        for ex in examples:
            btn = ttk.Button(ex_frame, text=ex,
                             command=lambda e=ex: self.fill_example(e))
            btn.pack(side=tk.LEFT, padx=2)

    # ---------- SQL 展示与操作区 ----------
    def create_sql_area(self, parent):
        frame = ttk.LabelFrame(parent, text="自动生成 SQL 语句", padding=5)
        frame.pack(fill=tk.X, pady=5)

        # 双行布局：左侧标题，右侧操作按钮
        control_frame = ttk.Frame(frame)
        control_frame.pack(fill=tk.X)

        # 标题（占位）
        ttk.Label(control_frame, text="").pack(side=tk.LEFT)

        # 按钮
        btn_frame = ttk.Frame(control_frame)
        btn_frame.pack(side=tk.RIGHT)
        self.copy_btn = ttk.Button(btn_frame, text="复制 SQL", command=self.copy_sql)
        self.copy_btn.pack(side=tk.LEFT, padx=2)
        self.execute_manual_btn = ttk.Button(btn_frame, text="手动修改执行",
                                             command=self.execute_manual_sql)
        self.execute_manual_btn.pack(side=tk.LEFT, padx=2)

        # SQL 文本框（只读，带简单高亮）
        self.sql_text = scrolledtext.ScrolledText(frame, height=6,
                                                  font=('Consolas', 10),
                                                  state='normal')
        self.sql_text.pack(fill=tk.X, pady=(5,0))
        # 绑定修改事件用于高亮（简化为改变颜色）
        self.sql_text.bind('<KeyRelease>', self.highlight_sql)

        # 初始颜色标签
        self.sql_text.tag_configure('sql_good', foreground='green')
        self.sql_text.tag_configure('sql_bad', foreground='red')

    # ---------- 结果表格区 ----------
    def create_result_area(self, parent):
        self.result_frame = ttk.LabelFrame(parent, text="查询结果表格", padding=5)
        self.result_frame.pack(fill=tk.BOTH, expand=True, pady=5)

        # 使用 Notebook 支持多标签页显示多个查询结果
        self.result_notebook = ttk.Notebook(self.result_frame)
        self.result_notebook.pack(fill=tk.BOTH, expand=True)

    # ---------- 日志区（可折叠） ----------
    def create_log_area(self, parent):
        self.log_frame = ttk.LabelFrame(parent, text="运行日志（点击折叠/展开）", padding=5)
        self.log_frame.pack(fill=tk.X, pady=5)

        # 折叠/展开按钮
        self.log_toggle_btn = ttk.Button(self.log_frame, text="折叠 ▲",
                                         command=self.toggle_log)
        self.log_toggle_btn.pack(side=tk.RIGHT)

        # 日志文本框（带滚动）
        self.log_text = scrolledtext.ScrolledText(self.log_frame, height=8,
                                                  font=('Consolas', 9),
                                                  state='normal')
        self.log_text.pack(fill=tk.X, pady=(5,0))

        # 配置颜色标签
        for level, color in [('INFO', 'black'), ('WARNING', 'orange'),
                             ('ERROR', 'red'), ('DEBUG', 'gray')]:
            self.log_text.tag_configure(level, foreground=color)

        # 日志折叠状态
        self.log_expanded = True

    # ---------- 日志重定向 ----------
    def setup_logging(self):
        # 移除默认 handler，添加自定义
        root_logger = logging.getLogger()
        root_logger.handlers.clear()
        handler = TextHandler(self.log_text)
        handler.setFormatter(logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s'))
        root_logger.addHandler(handler)
        root_logger.setLevel(logging.INFO)

    # ---------- 功能函数 ----------
    def update_model_status(self):
        model = self.model_var.get()
        if model == 'ollama':
            self.status_label.config(text="当前：本地 Ollama 模型")
        else:
            self.status_label.config(text="当前：DeepSeek 云端模型")

    def switch_model(self, event=None):
        # 重新初始化 LLMAPI（需重新加载配置）
        model = self.model_var.get()
        # 修改全局配置（简单实现：重新实例化）
        global LLM_PROVIDER
        LLM_PROVIDER = model
        # 重新创建 LLM 实例
        self.llm = LLMAPI()
        self.corrector = SQLCorrector(self.db, self.llm)
        self.clarifier = Clarifier(self.llm)
        self.update_model_status()
        logging.info(f"已切换模型为 {model}")

    def fill_example(self, text):
        self.input_text.delete(1.0, tk.END)
        self.input_text.insert(tk.END, text)

    def clear_all(self):
        self.input_text.delete(1.0, tk.END)
        self.sql_text.delete(1.0, tk.END)
        self.clear_result_table()
        self.log_text.delete(1.0, tk.END)
        # 清空日志也需要清空handler缓冲，但无需额外操作

    def clear_result_table(self):
        """清除所有结果标签页"""
        for tab_id in self.result_notebook.tabs():
            self.result_notebook.forget(tab_id)

    def copy_sql(self):
        sql = self.sql_text.get(1.0, tk.END).strip()
        if sql:
            self.root.clipboard_clear()
            self.root.clipboard_append(sql)
            messagebox.showinfo("提示", "SQL 已复制到剪贴板")
        else:
            messagebox.showwarning("提示", "没有 SQL 可复制")

    def execute_query(self):
        """主执行流程（Ctrl+Enter触发）"""
        question = self.input_text.get(1.0, tk.END).strip()
        if not question:
            messagebox.showwarning("提示", "请输入查询需求")
            return

        # 清空旧结果
        self.clear_result_table()
        self.sql_text.delete(1.0, tk.END)
        logging.info(f"收到查询需求：{question}")

        # 在线程中执行，避免界面卡死
        threading.Thread(target=self._process_query, args=(question,), daemon=True).start()

    def _is_show_all_query(self, question: str) -> bool:
        """Detect if user wants to see all tables' content."""
        patterns = [
            "显示所有表", "查看所有表", "所有表的内容", "全部表",
            "查询所有表", "所有表信息", "所有表数据",
            "显示全部数据", "查看全部数据", "所有数据", "全部数据",
            "列出所有", "展示所有表", "show all tables", "select * from",
            "所有表的数据", "每个表", "每张表", "全部信息",
            "查看数据", "看看数据", "看看表", "有哪些表",
        ]
        q = question.lower().replace(" ", "")
        return any(p.lower().replace(" ", "") in q for p in patterns)

    def _execute_multi_table_query(self):
        """Execute SELECT * on all tables and display in tabs."""
        tables = self.db.get_table_names()
        all_sql = []
        all_results = []
        for table in tables:
            sql = f"SELECT * FROM {table}"
            all_sql.append(sql)
            result = self.db.execute_sql(sql)
            all_results.append((table, sql, result))

        # 所有 GUI 操作放回主线程执行
        def _update_gui():
            displayed_sql = "; ".join(all_sql)
            self.update_sql_text(displayed_sql, is_good=True)
            for table, sql, result in all_results:
                if result["success"] and "rows" in result and result["rows"]:
                    self.display_result(result["columns"], result["rows"], tab_name=table)
            logging.info(f"多表查询完成，共 {len(tables)} 个表")
        self.root.after(0, _update_gui)
        return "; ".join(all_sql)

    def _process_query(self, question):
        try:
            # 多表查询快捷路径
            if self._is_show_all_query(question):
                # 数据库操作在后台，GUI 更新回主线程
                tables = self.db.get_table_names()
                all_sql = []
                all_results = []
                for table in tables:
                    sql = f"SELECT * FROM {table}"
                    all_sql.append(sql)
                    result = self.db.execute_sql(sql)
                    all_results.append((table, sql, result))

                def _show_all_tables():
                    self.clear_result_table()
                    displayed_sql = "; ".join(all_sql)
                    self.update_sql_text(displayed_sql, is_good=True)
                    for table, sql, result in all_results:
                        if result["success"] and "rows" in result and result["rows"]:
                            self.display_result(result["columns"], result["rows"], tab_name=table)
                    logging.info(f"多表查询完成，共 {len(tables)} 个表")
                self.root.after(0, _show_all_tables)
                return

            # 获取 Schema
            full_schema = self.db.get_schema_with_values()
            # Schema 链接 — 筛选相关表/列作为辅助提示
            linked_schema = self.linker.filter_schema_text(question, full_schema)

            # 歧义检测与澄清 (NEW)
            refined_question = question
            ambiguity = self.clarifier.check_ambiguity(question, full_schema)
            if ambiguity["is_ambiguous"] and ambiguity["clarifications"]:
                logging.info(f"检测到 {len(ambiguity['clarifications'])} 条歧义，弹出澄清对话框...")
                answers = self._show_clarification_dialog(ambiguity["clarifications"])
                if answers:
                    refined_question = self.clarifier.apply_clarification(question, answers)
                    logging.info(f"用户已澄清: {refined_question}")
                else:
                    logging.info("用户跳过澄清，使用原始查询。")

            # 检索 Few-Shot
            examples = self.fewshot.retrieve(refined_question, top_k=3)
            # 构建 Prompt
            prompt = PromptTemplate.build_prompt(refined_question, full_schema, examples,
                                                 schema_link_info=linked_schema)
            logging.debug("Prompt 预览：\n" + prompt[:200] + "...")

            # 调用 LLM
            sql = self.llm.generate(prompt)
            if not sql:
                self.root.after(0, lambda: self.update_sql_text("生成 SQL 失败，请检查 LLM 服务。", is_error=True))
                return
            sql = sql.replace('```sql', '').replace('```', '').strip()

            # 自纠错
            corrected_sql, success, msg = self.corrector.correct(refined_question, sql, full_schema)
            if success:
                # 执行 SQL（线程安全，不涉及 GUI）
                result = self.db.execute_sql(corrected_sql)

                # GUI 更新放回主线程
                def _update_gui():
                    self.update_sql_text(f"{corrected_sql}", is_good=True)
                    if result["success"]:
                        if "rows" in result and result["rows"]:
                            self.display_result(result["columns"], result["rows"])
                            logging.info(f"查询成功，返回 {len(result['rows'])} 行")
                        else:
                            logging.info("查询成功，但结果为空")
                    else:
                        logging.error(f"执行失败：{result['error']}")
                        self.update_sql_text(f"执行错误：{result['error']}", is_error=True)
                self.root.after(0, _update_gui)
            else:
                def _update_gui_error():
                    logging.error(f"纠正失败：{msg}")
                    self.update_sql_text(f"纠正失败：{msg}\n最后 SQL: {corrected_sql}", is_error=True)
                self.root.after(0, _update_gui_error)

        except Exception as e:
            logging.error(f"处理异常：{str(e)}", exc_info=True)
            self.root.after(0, lambda err=str(e): self.update_sql_text(f"系统错误：{err}", is_error=True))

    # ------------------------------------------------------------------
    # 歧义澄清对话框（在主线程中弹出，线程安全）
    # ------------------------------------------------------------------

    def _show_clarification_dialog(self, clarifications: list) -> list:
        """在 GUI 主线程弹出澄清对话框，收集用户选择。

        通过 threading.Event 实现跨线程同步等待。
        返回: [(prompt, chosen_option), ...] 或空列表（用户取消）。
        """
        import threading
        result_holder = {"answers": []}
        done_event = threading.Event()

        def _create_dialog():
            dialog = tk.Toplevel(self.root)
            dialog.title("查询澄清")
            dialog.geometry("520x380")
            dialog.resizable(False, False)
            dialog.transient(self.root)
            dialog.grab_set()

            # 居中
            dialog.update_idletasks()
            x = self.root.winfo_rootx() + (self.root.winfo_width() - 520) // 2
            y = self.root.winfo_rooty() + (self.root.winfo_height() - 380) // 2
            dialog.geometry(f"+{x}+{y}")

            # 标题
            header = ttk.Label(
                dialog,
                text="⚠ 您的查询存在歧义，请选择以下选项以明确意图：",
                font=("Microsoft YaHei", 11),
                wraplength=480,
                padding=(10, 10),
            )
            header.pack(fill=tk.X)

            # 存储每个澄清问题的 StringVar
            selections = []
            for i, cl in enumerate(clarifications):
                frame = ttk.LabelFrame(dialog, text=f"问题 {i+1}: {cl['prompt']}", padding=(8, 4))
                frame.pack(fill=tk.X, padx=12, pady=(8, 2))

                var = tk.StringVar(value="")
                selections.append((cl["prompt"], var))
                for j, opt in enumerate(cl["options"]):
                    rb = ttk.Radiobutton(frame, text=opt, variable=var, value=opt)
                    rb.pack(anchor=tk.W, padx=20, pady=1)

                # Skip option
                skip_rb = ttk.Radiobutton(
                    frame, text="（跳过此条）", variable=var, value="__SKIP__"
                )
                skip_rb.pack(anchor=tk.W, padx=20, pady=1)

            def _on_confirm():
                answers = []
                for prompt, var in selections:
                    val = var.get()
                    if val and val != "__SKIP__":
                        answers.append((prompt, val))
                result_holder["answers"] = answers
                dialog.destroy()
                done_event.set()

            def _on_cancel():
                result_holder["answers"] = []
                dialog.destroy()
                done_event.set()

            btn_frame = ttk.Frame(dialog, padding=(10, 10))
            btn_frame.pack(fill=tk.X, side=tk.BOTTOM)
            confirm_btn = tk.Button(
                btn_frame, text="确认并生成SQL", command=_on_confirm,
                bg="#4CAF50", fg="white", padx=16, pady=4, font=("Microsoft YaHei", 10)
            )
            confirm_btn.pack(side=tk.RIGHT, padx=6)
            cancel_btn = tk.Button(
                btn_frame, text="跳过澄清", command=_on_cancel,
                bg="#9E9E9E", fg="white", padx=12, pady=4, font=("Microsoft YaHei", 10)
            )
            cancel_btn.pack(side=tk.RIGHT, padx=6)

            dialog.protocol("WM_DELETE_WINDOW", _on_cancel)

        # 在主线程中创建对话框
        self.root.after(0, _create_dialog)
        # 阻塞当前线程直到用户完成选择
        done_event.wait()
        return result_holder["answers"]


    def update_sql_text(self, text, is_good=False, is_error=False):

        """更新 SQL 文本框并着色"""
        self.sql_text.delete(1.0, tk.END)
        self.sql_text.insert(tk.END, text)
        # 清除旧标签
        self.sql_text.tag_remove('sql_good', 1.0, tk.END)
        self.sql_text.tag_remove('sql_bad', 1.0, tk.END)
        if is_error:
            self.sql_text.tag_add('sql_bad', 1.0, tk.END)
        elif is_good:
            self.sql_text.tag_add('sql_good', 1.0, tk.END)

    def _make_result_tab(self, tab_name, columns, rows):
        """创建一个带 Treeview 的结果标签页"""
        frame = ttk.Frame(self.result_notebook)
        tree = ttk.Treeview(frame, show='headings')
        tree.pack(fill=tk.BOTH, expand=True)

        vsb = ttk.Scrollbar(frame, orient="vertical", command=tree.yview)
        vsb.pack(side=tk.RIGHT, fill=tk.Y)
        tree.configure(yscrollcommand=vsb.set)
        tree.bind('<ButtonRelease-1>', self.copy_cell)

        safe_columns = [str(col) for col in columns]
        tree['columns'] = safe_columns
        for col in safe_columns:
            tree.heading(col, text=col)
            tree.column(col, width=100, anchor='center')
        for row in rows:
            values = [str(v) for v in row]
            tree.insert('', tk.END, values=values)

        self.result_notebook.add(frame, text=tab_name)
        self.result_notebook.select(frame)
        return tree

    def display_result(self, columns, rows, tab_name="查询结果"):
        """在 Notebook 标签页中显示查询结果"""
        self._make_result_tab(tab_name, columns, rows)

    def execute_manual_sql(self):
        """手动修改 SQL 后执行"""
        sql = self.sql_text.get(1.0, tk.END).strip()
        if not sql:
            messagebox.showwarning("提示", "请输入 SQL 语句")
            return
        # 清空结果
        self.clear_result_table()
        logging.info(f"手动执行 SQL：{sql}")
        result = self.db.execute_sql(sql)
        if result["success"]:
            if "rows" in result and result["rows"]:
                self.display_result(result["columns"], result["rows"])
                logging.info(f"手动执行成功，返回 {len(result['rows'])} 行")
            else:
                logging.info("手动执行成功，无结果")
        else:
            logging.error(f"手动执行失败：{result['error']}")
            messagebox.showerror("执行错误", result['error'])

    def _get_current_tree(self):
        """获取当前选中标签页的 Treeview"""
        cur = self.result_notebook.select()
        if not cur:
            return None
        for child in self.result_notebook.children[cur].winfo_children():
            if isinstance(child, ttk.Treeview):
                return child
        return None

    def export_csv(self):
        """导出当前查询结果为 CSV"""
        tree = self._get_current_tree()
        if tree is None:
            messagebox.showwarning("提示", "没有数据可导出")
            return
        children = tree.get_children()
        if not children:
            messagebox.showwarning("提示", "没有数据可导出")
            return
        columns = tree['columns']
        # 选择保存路径
        file_path = filedialog.asksaveasfilename(
            defaultextension=".csv",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")]
        )
        if not file_path:
            return
        try:
            with open(file_path, 'w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow(columns)
                for item in children:
                    row = tree.item(item)['values']
                    writer.writerow(row)
            messagebox.showinfo("提示", f"结果已导出到 {file_path}")
            logging.info(f"结果导出至 {file_path}")
        except Exception as e:
            messagebox.showerror("错误", f"导出失败：{str(e)}")

    def reset_database(self):
        """重置数据库（删除并重新创建表）"""
        if messagebox.askyesno("确认", "重置数据库将删除所有现有数据，确定继续？"):
            import os
            from config import DB_PATH
            if os.path.exists(DB_PATH):
                os.remove(DB_PATH)
                 # 重新初始化后端组件
            self.db = Database()
            self.linker = SchemaLinker(self.db)
            self.corrector = SQLCorrector(self.db, self.llm)
            self.clarifier = Clarifier(self.llm)
            logging.info("数据库已重置")
            messagebox.showinfo("提示", "数据库重置成功")
             # 清空结果表格
            self.clear_result_table()

    def copy_cell(self, event):
        # 简单复制选中单元格内容（仅演示，可扩展）
        pass

    def highlight_sql(self, event=None):
        """简单 SQL 关键字高亮（仅演示，未真正实现）"""
        # 可扩展，但为简化，保留为占位
        pass

    def toggle_log(self):
        if self.log_expanded:
            self.log_text.pack_forget()
            self.log_toggle_btn.config(text="展开 ▼")
        else:
            self.log_text.pack(fill=tk.X, pady=(5,0))
            self.log_toggle_btn.config(text="折叠 ▲")
        self.log_expanded = not self.log_expanded

    # ---------- 历史记录管理 ----------
    def load_history(self):
        try:
            with open(self.history_file, 'r', encoding='utf-8') as f:
                self.history_queries = json.load(f)
        except:
            self.history_queries = []

    def save_history(self):
        # 保存最近10条
        with open(self.history_file, 'w', encoding='utf-8') as f:
            json.dump(self.history_queries[-10:], f, ensure_ascii=False, indent=2)

    def add_history(self, query):
        if query not in self.history_queries:
            self.history_queries.append(query)
            self.save_history()

    def on_close(self):
        self.save_history()
        self.root.destroy()

# ========== 启动 ==========
if __name__ == "__main__":
    root = tk.Tk()
    app = Text2SQLGUI(root)
    root.mainloop()