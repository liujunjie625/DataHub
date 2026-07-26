# gui.py — NL2SQL GUI（改进版：思考过程可视化）
import tkinter as tk
from tkinter import ttk, messagebox, scrolledtext, filedialog
import threading
import logging
import csv
import json
from agent import Agent, ThinkingStep, StepType
from database import Database
from llm_api import LLMAPI
from dynamic_fewshot import DynamicFewShot
from schema_linker import SchemaLinker
from clarifier import Clarifier
from config import LLM_PROVIDER

# ========== 颜色主题 ==========
COLORS = {
    StepType.THOUGHT:    ('#E3F2FD', '#1565C0', '💭 思考'),
    StepType.PLAN:       ('#F3E5F5', '#7B1FA2', '📋 规划'),
    StepType.TOOL_CALL:  ('#FFF3E0', '#E65100', '🔧 调用工具'),
    StepType.TOOL_RESULT:('#E8F5E9', '#2E7D32', '✅ 工具结果'),
    StepType.ERROR:      ('#FFEBEE', '#C62828', '❌ 错误'),
    StepType.REFLECTION: ('#EDE7F6', '#4527A0', '🔄 反思'),
    StepType.FINAL:      ('#E8F5E9', '#1B5E20', '🎯 最终答案'),
}

# ========== 日志重定向到 GUI 文本控件 ==========
class TextHandler(logging.Handler):
    def __init__(self, text_widget):
        super().__init__()
        self.text_widget = text_widget
        self.tag_configs = {
            'INFO': ('#333333',),
            'WARNING': ('#E65100',),
            'ERROR': ('#C62828',),
            'DEBUG': ('#757575',)
        }

    def emit(self, record):
        msg = self.format(record)
        color = self.tag_configs.get(record.levelname, ('#333333',))[0]
        self.text_widget.insert(tk.END, msg + '\n', (record.levelname,))
        self.text_widget.see(tk.END)


# ========== 思考步骤卡片组件 ==========
class ThinkingStepCard(tk.Frame):
    """单个思考步骤的卡片。"""
    def __init__(self, parent, step: ThinkingStep):
        bg, fg, prefix = COLORS.get(step.type, ('#F5F5F5', '#333333', '•'))
        super().__init__(parent, bg=bg, highlightbackground=fg,
                         highlightthickness=1, bd=0, padx=2, pady=2)
        self.pack(fill=tk.X, pady=2, padx=2)

        # 头部：图标 + 类型 + 迭代次数
        header = tk.Frame(self, bg=bg)
        header.pack(fill=tk.X, padx=4, pady=(2,0))

        header_text = f"{prefix}  第{step.iteration}轮"
        tk.Label(header, text=header_text, bg=bg, fg=fg,
                 font=('Microsoft YaHei', 9, 'bold')).pack(side=tk.LEFT)

        # 内容区
        body_frame = tk.Frame(self, bg=bg)
        body_frame.pack(fill=tk.X, padx=8, pady=(2,6))

        # 主要文本
        content_text = step.content[:600]
        if len(step.content) > 600:
            content_text += "..."
        tk.Label(body_frame, text=content_text, bg=bg, fg='#333333',
                 font=('Microsoft YaHei', 9), wraplength=700,
                 justify=tk.LEFT, anchor='w').pack(fill=tk.X)

        # 如果有关键详情，显示
        if step.detail:
            detail_parts = []
            if 'sql_preview' in step.detail and step.detail['sql_preview']:
                sql = step.detail['sql_preview']
                detail_parts.append(f"SQL: {sql[:200]}...")
            if 'error' in step.detail and step.detail['error']:
                err = str(step.detail['error'])[:300]
                detail_parts.append(f"错误: {err}")
            if 'summary' in step.detail and step.detail['summary']:
                detail_parts.append(str(step.detail['summary'])[:300])
            if 'success' in step.detail:
                status = "✓ 成功" if step.detail['success'] else "✗ 失败"
                detail_parts.append(f"状态: {status}")

            if detail_parts:
                detail_text = " | ".join(detail_parts)
                tk.Label(body_frame, text=detail_text, bg=bg, fg='#666666',
                         font=('Consolas', 8), wraplength=700,
                         justify=tk.LEFT, anchor='w').pack(fill=tk.X, pady=(2,0))


# ========== 可滚动思考面板 ==========
class ThinkingPanel(tk.Frame):
    """可滚动的思考过程面板。"""
    def __init__(self, parent):
        super().__init__(parent)

        # Canvas + Scrollbar 实现滚动
        self.canvas = tk.Canvas(self, bg='#FAFAFA', highlightthickness=0)
        scrollbar = ttk.Scrollbar(self, orient=tk.VERTICAL, command=self.canvas.yview)
        self.scrollable_frame = tk.Frame(self.canvas, bg='#FAFAFA')

        self.scrollable_frame.bind(
            "'<Configure>'",
            lambda e: self.canvas.configure(scrollregion=self.canvas.bbox('all'))
        )

        self.canvas_window = self.canvas.create_window(
            (0, 0), window=self.scrollable_frame, anchor='nw'
        )
        self.canvas.configure(yscrollcommand=scrollbar.set)

        # 让内部 frame 的宽度跟随 canvas
        self.canvas.bind('<Configure>', self._on_canvas_configure)

        self.canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        # 鼠标滚轮支持
        self.canvas.bind_all('<MouseWheel>', self._on_mousewheel)
        self.step_count = 0

    def _on_canvas_configure(self, event):
        self.canvas.itemconfig(self.canvas_window, width=event.width)

    def _on_mousewheel(self, event):
        self.canvas.yview_scroll(int(-1 * (event.delta / 120)), 'units')

    def clear(self):
        for widget in self.scrollable_frame.winfo_children():
            widget.destroy()
        self.step_count = 0

    def add_step(self, step: ThinkingStep):
        self.step_count += 1
        card = ThinkingStepCard(self.scrollable_frame, step)
        # 自动滚动到底部
        self.canvas.yview_moveto(1.0)


# ========== 主 GUI 类 ==========
class Text2SQLGUI:
    def __init__(self, root):
        self.root = root
        root.title('NL2SQL 自然语言转SQL智能查询工具')
        root.geometry('1100x850')
        root.minsize(950, 700)

        # 初始化后端组件
        self.db = Database()
        self.llm = LLMAPI()
        self.fewshot = DynamicFewShot()
        self.linker = SchemaLinker(self.db)
        self.clarifier = Clarifier(self.llm)

        # 历史查询记录
        self.history_queries = []
        self.history_file = 'query_history.json'
        self.load_history()

        self.current_model = LLM_PROVIDER
        self._query_thread = None
        self._pending_clarification = None

        # 构建界面
        self.create_widgets()
        self.setup_logging()
        self.update_model_status()

        self.root.bind('<Control-Return>', lambda e: self.execute_query())
        self.root.protocol('WM_DELETE_WINDOW', self.on_close)

    # ---------- 创建所有控件 ----------
    def create_widgets(self):
        main_frame = ttk.Frame(self.root, padding=5)
        main_frame.pack(fill=tk.BOTH, expand=True)

        # 1. 顶部控制栏
        self.create_top_bar(main_frame)

        # 2. 自然语言输入区
        self.create_input_area(main_frame)

        # 3. 思考过程面板（新增！）
        self.create_thinking_panel(main_frame)

        # 4. SQL 展示与操作区
        self.create_sql_area(main_frame)

        # 5. 数据结果展示区
        self.create_result_area(main_frame)

        # 6. 底部日志调试区
        self.create_log_area(main_frame)

    # ---------- 顶部控制栏 ----------
    def create_top_bar(self, parent):
        top_frame = ttk.Frame(parent)
        top_frame.pack(fill=tk.X, pady=(0,5))

        title = ttk.Label(top_frame, text='NL2SQL 自然语言转SQL智能查询工具',
                          font=('Microsoft YaHei', 14, 'bold'))
        title.pack(side=tk.LEFT)

        btn_frame = ttk.Frame(top_frame)
        btn_frame.pack(side=tk.RIGHT)

        buttons = [
            ('清空全部', self.clear_all, '#757575'),
            ('执行查询', self.execute_query, '#4CAF50'),
            ('导出结果', self.export_csv, '#2196F3'),
            ('重置数据库', self.reset_database, '#FF9800'),
        ]
        for text, cmd, bg in buttons:
            btn = tk.Button(btn_frame, text=text, command=cmd,
                            bg=bg, fg='white', padx=10, pady=2,
                            font=('Microsoft YaHei', 9))
            btn.pack(side=tk.LEFT, padx=2)

        self.model_var = tk.StringVar(value=self.current_model)
        model_menu = ttk.Combobox(btn_frame, textvariable=self.model_var,
                                  values=['ollama', 'deepseek'],
                                  state='readonly', width=10)
        model_menu.pack(side=tk.LEFT, padx=5)
        model_menu.bind('<<ComboboxSelected>>', self.switch_model)

        self.status_label = ttk.Label(top_frame, text='当前：DeepSeek 模型',
                                      font=('Microsoft YaHei', 9), foreground='gray')
        self.status_label.pack(side=tk.RIGHT, padx=10)

    # ---------- 输入区 ----------
    def create_input_area(self, parent):
        frame = ttk.LabelFrame(parent, text='自然语言查询需求', padding=5)
        frame.pack(fill=tk.X, pady=5)

        self.input_text = scrolledtext.ScrolledText(frame, height=3,
            font=('Microsoft YaHei', 11), wrap=tk.WORD)
        self.input_text.pack(fill=tk.X)

        # 历史下拉 + 快捷提示
        bottom = ttk.Frame(frame)
        bottom.pack(fill=tk.X, pady=(3,0))

        self.history_var = tk.StringVar()
        self.history_combo = ttk.Combobox(bottom, textvariable=self.history_var,
            values=self.history_queries, state='readonly', width=50)
        self.history_combo.pack(side=tk.LEFT)
        self.history_combo.bind('<<ComboboxSelected>>',
                                lambda e: self.input_text.insert('1.0', self.history_var.get()))

        tips = ['示例：查询所有学生的姓名和年龄',
                '示例：数学成绩大于85的学生有哪些',
                '示例：各科平均分最高的课程是什么']
        self.tip_var = tk.StringVar(value=tips[0])
        tip_label = tk.Label(bottom, textvariable=self.tip_var,
                             font=('Microsoft YaHei', 9), fg='#999999')
        tip_label.pack(side=tk.RIGHT, padx=10)

        import random
        def rotate_tip():
            self.tip_var.set(random.choice(tips))
            self.root.after(5000, rotate_tip)
        rotate_tip()

    # ---------- 思考过程面板（新增！）----------
    def create_thinking_panel(self, parent):
        frame = ttk.LabelFrame(parent, text='🧠 思考过程（实时）', padding=5)
        frame.pack(fill=tk.BOTH, expand=False, pady=5)

        self.thinking_panel = ThinkingPanel(frame)
        self.thinking_panel.pack(fill=tk.BOTH, expand=True)

        # 设置固定高度
        frame.configure(height=250)
        frame.pack_propagate(False)

    # ---------- SQL 展示区 ----------
    def create_sql_area(self, parent):
        frame = ttk.LabelFrame(parent, text='生成的 SQL', padding=5)
        frame.pack(fill=tk.BOTH, expand=False, pady=5)

        self.sql_text = scrolledtext.ScrolledText(frame, height=5,
            font=('Consolas', 11), wrap=tk.NONE)
        self.sql_text.pack(fill=tk.BOTH, expand=True)

        # 简单语法高亮绑定
        self.sql_text.bind('<KeyRelease>', self.highlight_sql)

        btn_frame = ttk.Frame(frame)
        btn_frame.pack(fill=tk.X, pady=(3,0))
        tk.Button(btn_frame, text='手动执行 SQL', command=self.execute_manual_sql,
                  bg='#FF9800', fg='white', padx=8,
                  font=('Microsoft YaHei', 9)).pack(side=tk.RIGHT)

    # ---------- 结果展示区 ----------
    def create_result_area(self, parent):
        frame = ttk.LabelFrame(parent, text='查询结果', padding=5)
        frame.pack(fill=tk.BOTH, expand=True, pady=5)

        self.result_notebook = ttk.Notebook(frame)
        self.result_notebook.pack(fill=tk.BOTH, expand=True)

    # ---------- 日志区 ----------
    def create_log_area(self, parent):
        self.log_frame = ttk.LabelFrame(parent, text='调试日志', padding=5)
        self.log_expanded = False

        self.log_toggle_btn = tk.Button(
            parent, text='展开 ▼', command=self.toggle_log,
            bg='#E0E0E0', font=('Microsoft YaHei', 8), padx=6)
        self.log_toggle_btn.pack(anchor='e', pady=(2,0))

        self.log_text = scrolledtext.ScrolledText(self.log_frame, height=6,
            font=('Consolas', 9), wrap=tk.WORD, state=tk.DISABLED)
        self.log_text.pack(fill=tk.BOTH, expand=True)

        # 颜色标签
        for level, (color,) in TextHandler.tag_configs.copy().items():
            # copy 是因为 TextHandler 的格式可能不同
            pass
        self.log_text.tag_configure('INFO', foreground='#333333')
        self.log_text.tag_configure('WARNING', foreground='#E65100')
        self.log_text.tag_configure('ERROR', foreground='#C62828')
        self.log_text.tag_configure('DEBUG', foreground='#757575')

        # 初始不显示日志
        self.log_frame.pack_forget()

    # ---------- 设置日志 ----------
    def setup_logging(self):
        handler = TextHandler(self.log_text)
        handler.setFormatter(logging.Formatter('%(asctime)s [%(levelname)s] %(message)s',
                                                datefmt='%H:%M:%S'))
        logging.getLogger().addHandler(handler)
        logging.getLogger().setLevel(logging.INFO)

    # ---------- 核心：执行查询 ----------
    def execute_query(self):
        question = self.input_text.get('1.0', tk.END).strip()
        if not question:
            messagebox.showwarning('提示', '请输入查询需求')
            return

        # 禁用执行按钮，防止重复查询
        self._set_ui_state(running=True)

        # 清空之前的思考过程、SQL、结果
        self.clear_result_table()
        self.thinking_panel.clear()
        self.sql_text.delete('1.0', tk.END)

        # 保存历史
        self.add_history(question)

        # 添加初始信息到思考面板
        self.thinking_panel.add_step(ThinkingStep(
            type=StepType.THOUGHT,
            content=f'收到查询：{question}',
            iteration=0
        ))

        # 在后台线程中运行 Agent
        agent = Agent(self.db, self.llm, self.linker, self.fewshot, self.clarifier)
        self._query_thread = threading.Thread(
            target=self._run_agent_thread,
            args=(agent, question),
            daemon=True
        )
        self._query_thread.start()

    def _set_ui_state(self, running: bool):
        """设置 UI 状态（执行中/空闲）。"""
        state = tk.DISABLED if running else tk.NORMAL
        self.input_text.configure(state=state)
        # 找到执行按钮并更新文字
        for child in self.root.winfo_children():
            self._update_buttons(child, running)

    def _update_buttons(self, widget, running: bool):
        """递归更新按钮状态。"""
        if isinstance(widget, tk.Button):
            if widget.cget('text') == '执行查询':
                if running:
                    widget.configure(text='执行中...', bg='#9E9E9E', state=tk.DISABLED)
                else:
                    widget.configure(text='执行查询', bg='#4CAF50', state=tk.NORMAL)
        for child in widget.winfo_children():
            self._update_buttons(child, running)

    def _run_agent_thread(self, agent: Agent, question: str):
        """在后台线程中运行 Agent，通过 root.after 更新 GUI。"""
        result = None
        try:
            result = agent.run(
                question,
                clarification_callback=self._thread_safe_clarification,
                step_callback=self._thread_safe_step,
            )
        except Exception as e:
            logging.error(f'Agent 执行异常: {e}')
            self.root.after(0, self._on_query_error, str(e))
            return

        self.root.after(0, self._on_query_done, result)

    def _thread_safe_step(self, step: ThinkingStep):
        """线程安全的步骤回调：通过 root.after 回到主线程更新 GUI。"""
        # 复制 step 数据（避免跨线程引用问题）
        step_copy = ThinkingStep(
            type=step.type,
            content=step.content,
            detail=dict(step.detail),
            iteration=step.iteration,
        )
        self.root.after(0, self._on_thinking_step, step_copy)

    def _thread_safe_clarification(self, prompt: str, options: list):
        """线程安全的澄清回调。"""
        self._pending_clarification = (prompt, options, None)
        # 阻塞等待用户在对话框中的选择
        event = threading.Event()
        self._pending_clarification = (prompt, options, event)
        self.root.after(0, self._show_clarification_dialog, prompt, options, event)
        event.wait()  # 阻塞直到用户选择
        _, _, result = self._pending_clarification
        # result 是 [choice] 列表或 None
        if isinstance(result, list) and result:
            return result[0]
        return None

    # ---------- GUI 更新回调（在主线程中执行）----------
    def _on_thinking_step(self, step: ThinkingStep):
        """在思考面板中添加一条步骤。"""
        self.thinking_panel.add_step(step)

        # 如果是错误，且不在日志中，也加入日志
        if step.type == StepType.ERROR:
            logging.error(f'[{step.iteration}] {step.content}')

    def _show_clarification_dialog(self, prompt: str, options: list, event):
        """弹出澄清对话框。"""
        dialog = tk.Toplevel(self.root)
        dialog.title('需要澄清')
        dialog.geometry('450x250')
        dialog.transient(self.root)
        dialog.grab_set()

        tk.Label(dialog, text=prompt,
                 font=('Microsoft YaHei', 11), wraplength=420,
                 justify=tk.LEFT).pack(padx=15, pady=10)

        choice_var = tk.StringVar()

        for i, opt in enumerate(options):
            tk.Radiobutton(dialog, text=opt, variable=choice_var,
                           value=opt,
                           font=('Microsoft YaHei', 10)).pack(
                anchor=tk.W, padx=30, pady=2)

        def on_confirm():
            dialog.destroy()
            choice = choice_var.get()
            self._pending_clarification = (prompt, options, [choice] if choice else None)
            event.set()

        def on_skip():
            dialog.destroy()
            self._pending_clarification = (prompt, options, None)
            event.set()

        btn_frame = tk.Frame(dialog)
        btn_frame.pack(pady=10)
        tk.Button(btn_frame, text='确认', command=on_confirm,
                  bg='#4CAF50', fg='white', padx=15).pack(side=tk.LEFT, padx=5)
        tk.Button(btn_frame, text='跳过', command=on_skip,
                  bg='#9E9E9E', fg='white', padx=15).pack(side=tk.LEFT, padx=5)

    def _on_query_done(self, result: dict):
        """查询完成回调。"""
        self._query_thread = None
        self._set_ui_state(running=False)

        if result is None:
            return

        if result.get('success'):
            # 显示 SQL
            if result.get('sql'):
                self.sql_text.delete('1.0', tk.END)
                self.sql_text.insert('1.0', result['sql'])

            # 显示结果
            msg = result.get('result', {}).get('message', '完成')
            if isinstance(msg, dict):
                if 'rows' in msg:
                    self.display_result(msg.get('columns', []), msg['rows'])
                else:
                    logging.info(f'查询结果: {json.dumps(msg, ensure_ascii=False)}')
            elif isinstance(msg, str):
                logging.info(f'Agent 回复: {msg}')

        else:
            error_msg = result.get('error', '未知错误')
            self.thinking_panel.add_step(ThinkingStep(
                type=StepType.ERROR,
                content=f'查询失败: {error_msg}',
                iteration=result.get('iterations', 0)
            ))
            messagebox.showerror('查询失败', error_msg)

    def _on_query_error(self, error: str):
        """查询异常回调。"""
        self._query_thread = None
        self._set_ui_state(running=False)
        self.thinking_panel.add_step(ThinkingStep(
            type=StepType.ERROR,
            content=f'执行异常: {error}',
            iteration=0
        ))
        messagebox.showerror('执行异常', error)

    # ---------- 结果展示 ----------
    def clear_result_table(self):
        for tab in self.result_notebook.tabs():
            self.result_notebook.forget(tab)

    def _make_result_tab(self, tab_name, columns, rows):
        frame = ttk.Frame(self.result_notebook)
        tree = ttk.Treeview(frame, columns=columns, show='headings', height=10)

        vsb = ttk.Scrollbar(frame, orient=tk.VERTICAL, command=tree.yview)
        hsb = ttk.Scrollbar(frame, orient=tk.HORIZONTAL, command=tree.xview)
        tree.configure(yscrollcommand=vsb.set, xscrollcommand=hsb.set)

        tree.grid(row=0, column=0, sticky='nsew')
        vsb.grid(row=0, column=1, sticky='ns')
        hsb.grid(row=1, column=0, sticky='ew')
        frame.grid_rowconfigure(0, weight=1)
        frame.grid_columnconfigure(0, weight=1)

        safe_columns = [str(c) for c in columns]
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

    def display_result(self, columns, rows, tab_name='查询结果'):
        self._make_result_tab(tab_name, columns, rows)

    def execute_manual_sql(self):
        sql = self.sql_text.get('1.0', tk.END).strip()
        if not sql:
            messagebox.showwarning('提示', '请输入 SQL 语句')
            return
        self.clear_result_table()
        logging.info(f'手动执行 SQL：{sql[:200]}')
        result = self.db.execute_sql(sql)
        if result['success']:
            if 'rows' in result and result['rows']:
                self.display_result(result['columns'], result['rows'])
                logging.info(f'手动执行成功，返回 {len(result["rows"])} 行')
            else:
                logging.info('手动执行成功，无结果')
        else:
            logging.error(f'手动执行失败：{result["error"]}')
            messagebox.showerror('执行错误', result['error'])

    def _get_current_tree(self):
        cur = self.result_notebook.select()
        if not cur:
            return None
        for child in self.result_notebook.children[cur].winfo_children():
            if isinstance(child, ttk.Treeview):
                return child
        return None

    def export_csv(self):
        tree = self._get_current_tree()
        if tree is None:
            messagebox.showwarning('提示', '没有数据可导出')
            return
        children = tree.get_children()
        if not children:
            messagebox.showwarning('提示', '没有数据可导出')
            return
        columns = tree['columns']
        file_path = filedialog.asksaveasfilename(
            defaultextension='.csv',
            filetypes=[('CSV files', '*.csv'), ('All files', '*.*')]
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
            messagebox.showinfo('提示', f'结果已导出到 {file_path}')
        except Exception as e:
            messagebox.showerror('错误', f'导出失败：{str(e)}')

    def reset_database(self):
        if messagebox.askyesno('确认', '将重新连接 MySQL 数据库，确定继续？'):
            self.db = Database()
            self.linker = SchemaLinker(self.db)
            self.clarifier = Clarifier(self.llm)
            logging.info('数据库已重新连接')
            messagebox.showinfo('提示', '数据库重新连接成功')
            self.clear_result_table()

    def highlight_sql(self, event=None):
        pass  # 占位，可后续扩展语法高亮

    def toggle_log(self):
        if self.log_expanded:
            self.log_frame.pack_forget()
            self.log_toggle_btn.config(text='展开 ▼')
        else:
            self.log_frame.pack(fill=tk.BOTH, expand=False, pady=5)
            self.log_toggle_btn.config(text='折叠 ▲')
        self.log_expanded = not self.log_expanded

    def clear_all(self):
        self.input_text.delete('1.0', tk.END)
        self.sql_text.delete('1.0', tk.END)
        self.clear_result_table()
        self.thinking_panel.clear()

    def switch_model(self, event=None):
        new_model = self.model_var.get()
        if new_model != self.current_model:
            self.current_model = new_model
            self.llm = LLMAPI()
            self.clarifier = Clarifier(self.llm)
            self.update_model_status()
            logging.info(f'已切换到 {new_model} 模型')

    def update_model_status(self):
        if self.current_model == 'ollama':
            self.status_label.config(text='当前：本地 Ollama 模型')
        else:
            self.status_label.config(text='当前：DeepSeek 模型')

    # ---------- 历史记录管理 ----------
    def load_history(self):
        try:
            with open(self.history_file, 'r', encoding='utf-8') as f:
                self.history_queries = json.load(f)
        except:
            self.history_queries = []

    def save_history(self):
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
if __name__ == '__main__':
    root = tk.Tk()
    app = Text2SQLGUI(root)
    root.mainloop()
