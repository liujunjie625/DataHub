# gui.py
import tkinter as tk
from tkinter import ttk, messagebox, scrolledtext, filedialog
import threading
import logging
import csv
import json
import time
from database import Database
from llm_api import LLMAPI
from dynamic_fewshot import DynamicFewShot
from schema_linker import SchemaLinker
from clarifier import Clarifier
from agent import Agent
from config import LLM_PROVIDER


class TextHandler(logging.Handler):
    def __init__(self, text_widget):
        super().__init__()
        self.text_widget = text_widget

    def emit(self, record):
        msg = self.format(record)
        self.text_widget.insert(tk.END, msg + '\n')
        self.text_widget.see(tk.END)


# ============================================================================
# ChatBubbleFrame - a single conversation turn
# ============================================================================

class ChatBubbleFrame(ttk.Frame):
    """One question+answer bubble in the conversation."""
    def __init__(self, parent, question, sql, answer, rows, columns, index):
        super().__init__(parent, style='Card.TFrame')
        self.index = index
        self.sql = sql
        self.rows = rows
        self.columns = columns
        self._build(question, answer)

    def _build(self, question, answer):
        # ---- Question bubble (right-aligned) ----
        q_frame = ttk.Frame(self)
        q_frame.pack(fill=tk.X, pady=(5, 2), padx=8)

        q_label = tk.Label(q_frame, text="💬 你", font=('Microsoft YaHei', 9, 'bold'),
                           fg='#1565C0', anchor='w')
        q_label.pack(anchor='w')

        q_text = tk.Text(q_frame, height=2, font=('Microsoft YaHei', 11),
                         wrap=tk.WORD, bg='#E3F2FD', fg='#0D47A1',
                         relief='flat', padx=10, pady=8, bd=0)
        q_text.insert('1.0', question)
        q_text.config(state='disabled')
        q_text.pack(fill=tk.X, pady=(2, 0))

        # ---- SQL block (collapsible) ----
        if self.sql:
            sql_header = ttk.Frame(self)
            sql_header.pack(fill=tk.X, padx=8, pady=(8, 0))
            self.sql_visible = tk.BooleanVar(value=False)
            self.sql_toggle = ttk.Button(sql_header, text="📋 查看 SQL ▸",
                                         command=self._toggle_sql)
            self.sql_toggle.pack(side=tk.LEFT)

            copy_btn = ttk.Button(sql_header, text="复制",
                                  command=self._copy_sql)
            copy_btn.pack(side=tk.RIGHT)

            self.sql_frame = ttk.Frame(self)
            self.sql_text_widget = tk.Text(self.sql_frame, height=4,
                                           font=('Consolas', 10),
                                           bg='#FFF8E1', fg='#333',
                                           relief='flat', padx=10, pady=8, bd=0)
            self.sql_text_widget.insert('1.0', self.sql)
            self.sql_text_widget.config(state='disabled')

        # ---- Answer text ----
        ans_frame = ttk.Frame(self)
        ans_frame.pack(fill=tk.X, pady=(8, 2), padx=8)

        ans_label = tk.Label(ans_frame, text="🤖 助手", font=('Microsoft YaHei', 9, 'bold'),
                             fg='#2E7D32', anchor='w')
        ans_label.pack(anchor='w')

        ans_text = tk.Text(ans_frame, height=3, font=('Microsoft YaHei', 11),
                           wrap=tk.WORD, bg='#E8F5E9', fg='#1B5E20',
                           relief='flat', padx=10, pady=8, bd=0)
        ans_text.insert('1.0', answer)
        ans_text.config(state='disabled')
        ans_text.pack(fill=tk.X, pady=(2, 0))

        # ---- Data table (if rows exist) ----
        if self.rows and self.columns:
            self._build_table()

        # ---- Separator ----
        sep = ttk.Separator(self, orient='horizontal')
        sep.pack(fill=tk.X, padx=8, pady=(8, 4))

    def _build_table(self):
        table_frame = ttk.Frame(self)
        table_frame.pack(fill=tk.X, padx=8, pady=(5, 0))

        tree = ttk.Treeview(table_frame, show='headings', height=min(len(self.rows), 8))
        tree['columns'] = [str(c) for c in self.columns]
        for col in self.columns:
            tree.heading(col, text=str(col))
            tree.column(col, width=100, anchor='center')
        for row in self.rows[:50]:
            tree.insert('', tk.END, values=[str(v) for v in row])
        tree.pack(fill=tk.X)

        if len(self.rows) > 50:
            hint = ttk.Label(table_frame,
                             text=f"（仅显示前50条，共{len(self.rows)}条结果）",
                             font=('Microsoft YaHei', 8), foreground='gray')
            hint.pack(anchor='e')

    def _toggle_sql(self):
        if self.sql_visible.get():
            self.sql_frame.pack_forget()
            self.sql_toggle.config(text="📋 查看 SQL ▸")
            self.sql_visible.set(False)
        else:
            self.sql_frame.pack(fill=tk.X, padx=8, pady=(2, 0))
            self.sql_text_widget.pack(fill=tk.X)
            self.sql_toggle.config(text="📋 隐藏 SQL ▾")
            self.sql_visible.set(True)

    def _copy_sql(self):
        if self.sql:
            self.winfo_toplevel().clipboard_clear()
            self.winfo_toplevel().clipboard_append(self.sql)


# ============================================================================
# Main Application
# ============================================================================

class Text2SQLGUI:
    def __init__(self, root):
        self.root = root
        root.title("NL2SQL 自然语言转SQL智能查询助手")
        root.geometry("1050x780")
        root.minsize(900, 650)
        root.configure(bg='#FAFAFA')

        # Conversation memory
        self.conversation = []  # list of {role, content}
        self.chat_bubbles = []  # ChatBubbleFrame instances
        self.chat_index = 0

        # Settings
        self.history_file = "query_history.json"
        self.load_history()
        self.current_model = LLM_PROVIDER

        # Build UI
        self._create_widgets()
        self._setup_logging()
        self._init_backend()
        self._update_status()

        # Bindings
        self.root.bind('<Control-Return>', lambda e: self._send_message())
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        # Focus input
        self.input_text.focus_set()

    # ==================================================================
    # Backend Init
    # ==================================================================

    def _init_backend(self):
        self.llm = LLMAPI()
        self.clarifier = Clarifier(self.llm)

        try:
            self.db = Database()
        except Exception as e:
            logging.error("数据库初始化失败: %s", e)
            self.db = Database.__new__(Database)
            self.db.connected = False
            self.db.connect_error = str(e)

        self.fewshot = None
        self.linker = None
        self._embedding_status = "loading"

        threading.Thread(target=self._load_embedding, daemon=True).start()
        self._poll_embedding()

    def _load_embedding(self):
        logging.info("正在后台加载语义模型……")
        try:
            fewshot = DynamicFewShot()
            self.fewshot = fewshot
            self._embedding_status = "ready" if fewshot.is_ready else "degraded"
        except Exception as e:
            self._embedding_status = "degraded"
            self.fewshot = DynamicFewShot.__new__(DynamicFewShot)
            self.fewshot.embedder = None
            self.fewshot.embedder_error = str(e)
            self.fewshot.examples = []

        try:
            self.linker = SchemaLinker(self.db)
        except Exception:
            self.linker = SchemaLinker.__new__(SchemaLinker)
            self.linker.db = self.db
            self.linker.embedder = None
            self.linker.table_names = []
            self.linker.table_descriptions = []
            self.linker.column_map = {}

        self.root.after(0, self._on_embedding_ready)

    def _poll_embedding(self):
        if self._embedding_status == "loading":
            self.root.after(500, self._poll_embedding)

    def _on_embedding_ready(self):
        if self.fewshot and self.fewshot.is_ready:
            self._embedding_status = "ready"
        else:
            self._embedding_status = "degraded"
        self._update_status()

    # ==================================================================
    # UI Creation
    # ==================================================================

    def _create_widgets(self):
        # ---- Top bar ----
        top = ttk.Frame(self.root, padding=(8, 6))
        top.pack(fill=tk.X)

        title = tk.Label(top, text="🧠 NL2SQL 智能查询助手",
                         font=('Microsoft YaHei', 15, 'bold'),
                         fg='#1A237E', bg='#FAFAFA')
        title.pack(side=tk.LEFT)

        # Right controls
        ctrl = ttk.Frame(top)
        ctrl.pack(side=tk.RIGHT)

        self.model_var = tk.StringVar(value=self.current_model)
        model_menu = ttk.Combobox(ctrl, textvariable=self.model_var,
                                  values=['ollama', 'deepseek'],
                                  state='readonly', width=10)
        model_menu.pack(side=tk.LEFT, padx=3)
        model_menu.bind('<<ComboboxSelected>>', self._switch_model)

        ttk.Button(ctrl, text="清空对话", command=self._clear_chat).pack(side=tk.LEFT, padx=3)
        ttk.Button(ctrl, text="重连数据库", command=self._reset_db).pack(side=tk.LEFT, padx=3)
        ttk.Button(ctrl, text="导出CSV", command=self._export_csv).pack(side=tk.LEFT, padx=3)

        self.status_label = tk.Label(top, text="初始化中……",
                                     font=('Microsoft YaHei', 8),
                                     fg='#888', bg='#FAFAFA')
        self.status_label.pack(side=tk.RIGHT, padx=8)

        # ---- Main content area ----
        main = ttk.Frame(self.root)
        main.pack(fill=tk.BOTH, expand=True, padx=5)

        # Conversation canvas (scrollable)
        self.chat_canvas = tk.Canvas(main, bg='#FAFAFA', highlightthickness=0)
        scrollbar = ttk.Scrollbar(main, orient='vertical', command=self.chat_canvas.yview)
        self.chat_frame = ttk.Frame(self.chat_canvas)

        self.chat_frame.bind('<Configure>',
                             lambda e: self.chat_canvas.configure(
                                 scrollregion=self.chat_canvas.bbox('all')))
        self.chat_canvas.create_window((0, 0), window=self.chat_frame, anchor='nw',
                                       width=self.chat_canvas.winfo_reqwidth())
        self.chat_canvas.configure(yscrollcommand=scrollbar.set)

        self.chat_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        # Mouse wheel binding
        self.chat_canvas.bind('<Enter>', self._bind_mousewheel)
        self.chat_canvas.bind('<Leave>', self._unbind_mousewheel)
        self.chat_canvas.bind('<Configure>', self._on_canvas_configure)

        # Welcome message
        self._add_welcome()

        # ---- Bottom input area ----
        bottom = ttk.Frame(self.root, padding=(8, 4))
        bottom.pack(fill=tk.X)

        # Quick examples
        ex_frame = ttk.Frame(bottom)
        ex_frame.pack(fill=tk.X, pady=(0, 4))
        examples = [
            "每个客户花了多少钱？按金额排序",
            "女性Gold会员下了多少单？",
            "销量最高的3个产品是什么？",
            "手机类产品平均价格是多少？",
            "评分低于4的产品有哪些？",
        ]
        for i, ex in enumerate(examples):
            btn = tk.Button(ex_frame, text=ex, font=('Microsoft YaHei', 8),
                            bg='#E8EAF6', fg='#3949AB', relief='flat',
                            cursor='hand2',
                            command=lambda e=ex: self._fill_input(e))
            btn.pack(side=tk.LEFT, padx=2, pady=1)

        # Input row
        input_row = ttk.Frame(bottom)
        input_row.pack(fill=tk.X)

        self.input_text = tk.Text(input_row, height=2, font=('Microsoft YaHei', 12),
                                  relief='solid', bd=1, padx=10, pady=6)
        self.input_text.pack(side=tk.LEFT, fill=tk.X, expand=True)

        self.send_btn = tk.Button(input_row, text="发送 ⏎", font=('Microsoft YaHei', 11, 'bold'),
                                  bg='#1A237E', fg='white', padx=16, pady=4,
                                  relief='flat', cursor='hand2',
                                  command=self._send_message)
        self.send_btn.pack(side=tk.RIGHT, padx=(6, 0))

        # ---- Collapsible log at very bottom ----
        self.log_frame = ttk.Frame(self.root)
        self.log_visible = False

        self.log_toggle = ttk.Button(bottom, text="📋 调试日志 ▸",
                                     command=self._toggle_log)
        self.log_toggle.pack(side=tk.LEFT, pady=(4, 0))

    def _add_welcome(self):
        welcome = ttk.Frame(self.chat_frame)
        welcome.pack(fill=tk.X, padx=10, pady=20)

        msg = tk.Label(welcome,
                       text="👋 你好！我是 NL2SQL 智能查询助手。\n\n"
                            "在下方输入自然语言查询需求，我会自动：\n"
                            "  • 理解你的意图\n"
                            "  • 检索相关的数据库表和字段\n"
                            "  • 生成并验证 SQL 语句\n"
                            "  • 展示查询结果\n\n"
                            "支持连续对话，可以基于上一轮的查询结果继续追问。",
                       font=('Microsoft YaHei', 11),
                       fg='#555', bg='#FAFAFA', justify='left')
        msg.pack(anchor='w')

    def _bind_mousewheel(self, event):
        self.chat_canvas.bind_all('<MouseWheel>', self._on_mousewheel)

    def _unbind_mousewheel(self, event):
        self.chat_canvas.unbind_all('<MouseWheel>')

    def _on_mousewheel(self, event):
        self.chat_canvas.yview_scroll(int(-1 * (event.delta / 120)), 'units')

    def _on_canvas_configure(self, event):
        self.chat_canvas.itemconfig(1, width=event.width)

    # ==================================================================
    # Logging
    # ==================================================================

    def _setup_logging(self):
        self.log_text = scrolledtext.ScrolledText(
            self.log_frame, height=6, font=('Consolas', 9),
            bg='#263238', fg='#ECEFF1', relief='flat'
        )

        root_logger = logging.getLogger()
        root_logger.handlers.clear()
        handler = TextHandler(self.log_text)
        handler.setFormatter(logging.Formatter(
            '%(asctime)s [%(levelname)s] %(message)s',
            datefmt='%H:%M:%S'
        ))
        root_logger.addHandler(handler)
        root_logger.setLevel(logging.INFO)

    def _toggle_log(self):
        if self.log_visible:
            self.log_frame.pack_forget()
            self.log_toggle.config(text="📋 调试日志 ▸")
        else:
            self.log_frame.pack(fill=tk.X, side=tk.BOTTOM, padx=5, pady=(0, 5))
            self.log_text.pack(fill=tk.BOTH)
            self.log_toggle.config(text="📋 调试日志 ▾")
        self.log_visible = not self.log_visible

    # ==================================================================
    # Actions
    # ==================================================================

    def _update_status(self):
        model = self.model_var.get()
        base = "本地 Ollama" if model == 'ollama' else "DeepSeek 云端"
        if self._embedding_status == "loading":
            extra = " | 语义模型加载中……"
        elif self._embedding_status == "degraded":
            extra = " | 语义功能已降级"
        else:
            extra = ""
        self.status_label.config(text=f"{base}{extra}")

    def _switch_model(self, event=None):
        model = self.model_var.get()
        global LLM_PROVIDER
        LLM_PROVIDER = model
        self.llm = LLMAPI()
        self.clarifier = Clarifier(self.llm)
        self._update_status()
        logging.info("已切换到 %s", model)

    def _fill_input(self, text):
        self.input_text.delete('1.0', tk.END)
        self.input_text.insert('1.0', text)
        self._send_message()

    def _clear_chat(self):
        for bubble in self.chat_bubbles:
            bubble.destroy()
        self.chat_bubbles.clear()
        self.conversation.clear()
        self.chat_index = 0
        self._add_welcome()
        logging.info("对话已清空")

    def _reset_db(self):
        if messagebox.askyesno("确认", "重新连接 MySQL 数据库？"):
            try:
                self.db = Database()
            except Exception as e:
                messagebox.showerror("错误", f"数据库连接失败：{e}")
                return
            threading.Thread(target=self._reload_linker, daemon=True).start()
            self.clarifier = Clarifier(self.llm)
            logging.info("数据库已重新连接")
            messagebox.showinfo("提示", "数据库重新连接成功")

    def _reload_linker(self):
        try:
            self.linker = SchemaLinker(self.db)
        except Exception:
            pass

    # ==================================================================
    # Send message & process
    # ==================================================================

    def _send_message(self):
        question = self.input_text.get('1.0', tk.END).strip()
        if not question:
            return

        # Disable send button
        self.send_btn.config(state='disabled', text="思考中……")
        self.input_text.delete('1.0', tk.END)

        # Add to conversation memory
        self.conversation.append({"role": "user", "content": question})

        # Build context from recent conversation
        context = self._build_context(question)

        # Process in background
        threading.Thread(
            target=self._process, args=(question, context), daemon=True
        ).start()

    def _build_context(self, current_question):
        """Build conversation context for the agent.
        Include the last 3 Q&A pairs for continuity."""
        if len(self.conversation) <= 1:
            return ""

        # Get last few exchanges
        recent = self.conversation[-7:]  # last 3-4 turns
        lines = ["## 对话历史（用于理解上下文）"]
        for item in recent[:-1]:  # exclude current question
            role = "用户" if item["role"] == "user" else "系统"
            lines.append(f"{role}: {item['content'][:200]}")
        lines.append(f"\n## 当前问题\n{current_question}")
        return "\n".join(lines)

    def _process(self, question, context):
        """Background processing thread."""
        try:
            # If context exists, prepend it for the agent
            agent_question = context if context else question

            agent = Agent(self.db, self.llm, self.linker, self.fewshot, self.clarifier)

            def _gui_clarify(prompt, options):
                answers = self._show_clarification_dialog([{
                    "prompt": prompt, "options": options,
                }])
                return answers[0][1] if answers else None

            result = agent.run(agent_question, clarification_callback=_gui_clarify)
            self.root.after(0, lambda: self._show_result(question, result))

        except Exception as e:
            logging.error("处理异常: %s", e, exc_info=True)
            self.root.after(0, lambda: self._show_error(question, str(e)))

    def _show_result(self, question, result):
        self.send_btn.config(state='normal', text="发送 ⏎")

        if result["success"]:
            sql = result.get("sql", "")
            rows = result.get("result", {}).get("rows")
            columns = result.get("result", {}).get("columns")
            msg = result.get("result", {}).get("message", "")

            # Build natural language answer
            if rows is not None and columns is not None:
                if len(rows) == 0:
                    answer = "查询执行成功，但没有找到匹配的数据。\n可能原因：筛选条件过于严格，或数据库中暂无符合条件的数据。"
                else:
                    answer = f"查询完成！共找到 {len(rows)} 条结果。\n\n{self._summarize_rows(columns, rows)}"
            elif msg:
                answer = msg[:500]
            else:
                answer = "查询已执行完成。"

            self.conversation.append({
                "role": "assistant",
                "content": answer,
                "sql": sql,
            })

            self._add_bubble(question, sql, answer, rows, columns)
            self._add_history(question)
        else:
            error = result.get("error", "未知错误")
            answer = f"❌ 查询失败：{error}\n\n请尝试换个方式描述你的需求，或检查数据库连接。"
            self._add_bubble(question, "", answer, None, None)

        self.input_text.focus_set()

    def _show_error(self, question, error):
        self.send_btn.config(state='normal', text="发送 ⏎")
        answer = f"⚠️ 处理异常：{error}"
        self._add_bubble(question, "", answer, None, None)
        self.input_text.focus_set()

    def _summarize_rows(self, columns, rows):
        """Build a concise text summary of results."""
        if not rows:
            return ""
        lines = [f"| {' | '.join(str(c) for c in columns)} |"]
        lines.append(f"| {' | '.join('---' for _ in columns)} |")
        for row in rows[:8]:
            lines.append(f"| {' | '.join(str(v)[:25] for v in row)} |")
        if len(rows) > 8:
            lines.append(f"\n（仅展示前8条，共{len(rows)}条）")
        return "\n".join(lines)

    def _add_bubble(self, question, sql, answer, rows, columns):
        self.chat_index += 1
        bubble = ChatBubbleFrame(self.chat_frame, question, sql, answer,
                                 rows, columns, self.chat_index)
        bubble.pack(fill=tk.X, padx=4, pady=2)
        self.chat_bubbles.append(bubble)

        # Auto-scroll to bottom
        self.root.after(100, lambda: self.chat_canvas.yview_moveto(1.0))

    # ==================================================================
    # Clarification dialog
    # ==================================================================

    def _show_clarification_dialog(self, clarifications):
        """Show clarification dialog with options + free-text input.
        Returns list of (prompt, answer) tuples.
        answer = '__GUESS__' means user wants AI to decide."""
        result_holder = {"answers": []}
        done_event = threading.Event()

        def _create():
            question_count = len(clarifications)
            dialog_height = 200 + question_count * 200
            dialog_height = min(dialog_height, 700)

            dialog = tk.Toplevel(self.root)
            dialog.title("需要澄清 - 请帮我理解你的需求")
            dialog.geometry(f"550x{dialog_height}")
            dialog.resizable(False, False)
            dialog.transient(self.root)
            dialog.grab_set()

            dialog.update_idletasks()
            x = self.root.winfo_rootx() + (self.root.winfo_width() - 550) // 2
            y = self.root.winfo_rooty() + (self.root.winfo_height() - dialog_height) // 2
            dialog.geometry(f"+{x}+{y}")

            # Header
            header = tk.Label(dialog,
                              text="⚠️ 你的查询存在多种理解方式\n"
                                   "请选择或直接描述你的真实意图：",
                              font=('Microsoft YaHei', 11, 'bold'),
                              fg='#E65100', wraplength=500, pady=8)
            header.pack()

            # Store (radio_var, custom_text_widget) pairs
            selections = []

            canvas = tk.Canvas(dialog, highlightthickness=0)
            scrollbar = ttk.Scrollbar(dialog, orient='vertical', command=canvas.yview)
            scroll_frame = ttk.Frame(canvas)
            scroll_frame.bind('<Configure>',
                              lambda e: canvas.configure(scrollregion=canvas.bbox('all')))
            canvas.create_window((0, 0), window=scroll_frame, anchor='nw')
            canvas.configure(yscrollcommand=scrollbar.set)
            canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5)
            scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

            for i, cl in enumerate(clarifications):
                frame = ttk.LabelFrame(scroll_frame,
                                       text=f"问题 {i + 1}: {cl['prompt']}",
                                       padding=(8, 8))
                frame.pack(fill=tk.X, padx=5, pady=(6, 2))

                var = tk.StringVar(value="__GUESS__")

                # Radio buttons for predefined options
                radio_frame = ttk.Frame(frame)
                radio_frame.pack(fill=tk.X, anchor='w')

                ttk.Label(radio_frame, text="📌 推荐选项：",
                          font=('Microsoft YaHei', 9, 'bold'),
                          foreground='#555').pack(anchor='w', pady=(0, 3))

                for opt in cl["options"]:
                    ttk.Radiobutton(radio_frame, text=opt, variable=var,
                                    value=opt).pack(anchor=tk.W, padx=15, pady=1)

                ttk.Radiobutton(radio_frame, text="🤷 让AI根据上下文自行判断",
                                variable=var,
                                value="__GUESS__").pack(anchor=tk.W, padx=15, pady=2)

                # Custom input
                custom_label = ttk.Label(frame, text="✏️ 或者自己描述（会覆盖上面的选择）：",
                                         font=('Microsoft YaHei', 9),
                                         foreground='#1976D2')
                custom_label.pack(anchor='w', pady=(8, 2))

                custom_text = tk.Text(frame, height=2, font=('Microsoft YaHei', 10),
                                      relief='solid', bd=1, padx=6, pady=4)
                custom_text.pack(fill=tk.X, padx=5)
                custom_text.insert('1.0', '')

                selections.append({
                    "prompt": cl["prompt"],
                    "var": var,
                    "text_widget": custom_text,
                })

            # Bottom buttons
            btn_frame = ttk.Frame(dialog, padding=(10, 8))
            btn_frame.pack(fill=tk.X, side=tk.BOTTOM)

            def _confirm():
                answers = []
                for sel in selections:
                    # Custom text takes priority over radio
                    custom = sel["text_widget"].get('1.0', tk.END).strip()
                    if custom:
                        answers.append((sel["prompt"], custom))
                    elif sel["var"].get() and sel["var"].get() != "__GUESS__":
                        answers.append((sel["prompt"], sel["var"].get()))
                    # else: __GUESS__ → agent decides, don't add
                result_holder["answers"] = answers
                dialog.destroy()
                done_event.set()

            def _cancel():
                # User cancelled → all __GUESS__
                result_holder["answers"] = [
                    (cl["prompt"], "__GUESS__") for cl in clarifications
                ]
                dialog.destroy()
                done_event.set()

            tk.Button(btn_frame, text="✅ 确认，生成 SQL", command=_confirm,
                      bg='#2E7D32', fg='white', padx=16, pady=5,
                      font=('Microsoft YaHei', 11, 'bold')).pack(side=tk.RIGHT, padx=6)
            tk.Button(btn_frame, text="全部交由AI判断", command=_cancel,
                      bg='#757575', fg='white', padx=12, pady=5,
                      font=('Microsoft YaHei', 10)).pack(side=tk.RIGHT, padx=6)

            hint = tk.Label(btn_frame,
                            text="💡 提示：什么都不选或不填 = 交给AI自行判断",
                            font=('Microsoft YaHei', 8), foreground='#999')
            hint.pack(side=tk.LEFT, padx=5)

            dialog.protocol("WM_DELETE_WINDOW", _cancel)

        self.root.after(0, _create)
        done_event.wait()
        return result_holder["answers"]

    # ==================================================================
    # Export
    # ==================================================================

    def _export_csv(self):
        # Find last bubble with data
        for bubble in reversed(self.chat_bubbles):
            if bubble.rows and bubble.columns:
                file_path = filedialog.asksaveasfilename(
                    defaultextension=".csv",
                    filetypes=[("CSV 文件", "*.csv"), ("所有文件", "*.*")]
                )
                if not file_path:
                    return
                try:
                    with open(file_path, 'w', newline='', encoding='utf-8-sig') as f:
                        writer = csv.writer(f)
                        writer.writerow(bubble.columns)
                        for row in bubble.rows:
                            writer.writerow(row)
                    messagebox.showinfo("提示", f"已导出到 {file_path}")
                    logging.info("导出CSV: %s", file_path)
                except Exception as e:
                    messagebox.showerror("错误", f"导出失败：{e}")
                return
        messagebox.showwarning("提示", "没有可导出的数据")

    # ==================================================================
    # History
    # ==================================================================

    def load_history(self):
        try:
            with open(self.history_file, 'r', encoding='utf-8') as f:
                self.history_queries = json.load(f)
        except Exception:
            self.history_queries = []

    def save_history(self):
        with open(self.history_file, 'w', encoding='utf-8') as f:
            json.dump(self.history_queries[-20:], f, ensure_ascii=False, indent=2)

    def _add_history(self, query):
        if query not in self.history_queries:
            self.history_queries.append(query)
            self.save_history()

    def _on_close(self):
        self.save_history()
        self.root.destroy()


# ==================================================================
# Entry
# ==================================================================

if __name__ == "__main__":
    root = tk.Tk()
    app = Text2SQLGUI(root)
    root.mainloop()