# gui.py
import os
import re
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import threading
import logging
import csv
import json
import time
from src.database import Database, MultiDatabase
from src.llm_api import LLMAPI
from src.dynamic_fewshot import DynamicFewShot
from src.schema_linker import SchemaLinker
from src.clarifier import Clarifier
from src.agent_factory import create_agent
from src.query_results import get_result_store
from src.threads import get_thread_store
from src.config import AGENT_RUNTIME_TIMEOUT, LLM_PROVIDER


class FileLogHandler(logging.Handler):
    """Log handler that writes debug-level logs to a file, keeping the GUI
    thinking panel clean for user-facing step descriptions."""

    _NOISE_PATTERNS = [
        "getaddrinfo failed",
        "Retrying in",
        "thrown while requesting HEAD",
        "WinError 10013",
    ]

    def __init__(self, log_path=None):
        super().__init__()
        import os as _os
        if log_path is None:
            log_path = _os.path.join(_os.path.dirname(__file__), "debug.log")
        self.log_path = log_path

    def emit(self, record):
        msg = self.format(record)
        if any(p in msg for p in self._NOISE_PATTERNS):
            return
        try:
            with open(self.log_path, 'a', encoding='utf-8') as f:
                f.write(msg + '\n')
        except Exception:
            pass


# ============================================================================
# SQL formatting — display generated SQL as one major clause per line
# ============================================================================

_SQL_CLAUSE_RE = re.compile(
    r'\b(?:'
    r'UNION\s+ALL|UNION|'
    r'INSERT\s+INTO|DELETE\s+FROM|UPDATE|'
    r'LEFT\s+(?:OUTER\s+)?JOIN|RIGHT\s+(?:OUTER\s+)?JOIN|'
    r'FULL\s+(?:OUTER\s+)?JOIN|CROSS\s+JOIN|INNER\s+JOIN|JOIN|'
    r'SELECT|FROM|WHERE|GROUP\s+BY|HAVING|ORDER\s+BY|'
    r'LIMIT|OFFSET|ON|SET|VALUES|WITH'
    r')\b',
    re.IGNORECASE)


def format_sql(sql):
    """Format a SQL statement for display: one major clause per line
    (SELECT / FROM / WHERE / ...), showing the full statement.

    String literals ('...', "...", `...`) are protected so keywords
    inside them are never reformatted.
    """
    if not sql:
        return ""
    sql = sql.strip()

    # 1. Hide string literals so clause keywords inside them are untouched
    literals = []

    def _hide(m):
        literals.append(m.group(0))
        return f"\x00{len(literals) - 1}\x00"

    sql = re.sub(r"'(?:[^']|'')*'|\"(?:[^\"]|\"\")*\"|`[^`]*`", _hide, sql)

    # 2. Collapse whitespace, then put each clause keyword on its own line
    sql = re.sub(r'\s+', ' ', sql)
    sql = _SQL_CLAUSE_RE.sub(lambda m: '\n' + m.group(0), sql)

    # 3. Restore the literals
    def _show(m):
        return literals[int(m.group(1))]

    sql = re.sub(r'\x00(\d+)\x00', _show, sql)

    lines = [ln.strip() for ln in sql.split('\n') if ln.strip()]
    return '\n'.join(lines)


# ============================================================================
# QueryBlock — one complete Q&A interaction (question + thinking + result)
# ============================================================================

class QueryBlock(ttk.Frame):
    """Encapsulates one complete query lifecycle:
    question → thinking process (scrollable, collapsible) → result.

    Each block is independent — users can revisit old questions and
    inspect their thinking processes at any time.
    """

    THINK_MIN_HEIGHT = 2   # compact start
    THINK_MAX_HEIGHT = 12  # moderate cap — room for steps but result still has space

    def __init__(self, parent, question, gui):
        super().__init__(parent)
        self.gui = gui
        self.question = question
        self.sql = ""
        self.thinking_visible = True
        self.result_card = None
        self._built_result = False
        self._last_rows = None
        self._last_columns = None
        self._step_count = 0
        self._think_started = time.time()
        self._think_done = False
        self._build()

    # ------------------------------------------------------------------
    # Build
    # ------------------------------------------------------------------

    def _build(self):
        # ---- Question header ----
        q_frame = tk.Frame(self, bg='#E9EFF6')
        q_frame.pack(fill=tk.X, padx=4, pady=(6, 0))
        tk.Label(q_frame, text=self.question,
                 font=('Microsoft YaHei', 10, 'bold'),
                 fg='#45607A', bg='#E9EFF6',
                 anchor='w', justify='left',
                 wraplength=700, padx=10, pady=6).pack(fill=tk.X)

        # ---- Thinking panel (collapsible, scrollable) ----
        self.think_container = tk.Frame(self, bg='#F4F7FA',
                                        highlightbackground='#DEE4EA',
                                        highlightthickness=1)

        # Title row — DeepSeek 式：整行标题即开关（✦ 思考中… / 已深度思考(用时N秒)）
        think_title = tk.Frame(self.think_container, bg='#F4F7FA')
        think_title.pack(fill=tk.X, padx=6, pady=(4, 2))

        self._think_header_var = tk.StringVar(value="✦ 思考中…")
        _hdr = tk.Label(think_title, textvariable=self._think_header_var,
                        font=('Microsoft YaHei', 9, 'bold'),
                        fg='#6C757D', bg='#F4F7FA', anchor='w', cursor='hand2')
        _hdr.pack(side=tk.LEFT)
        self._think_arrow = tk.Label(think_title, text="▾", fg='#9AA5B1',
                                     bg='#F4F7FA', cursor='hand2',
                                     font=('Microsoft YaHei', 10))
        self._think_arrow.pack(side=tk.RIGHT, padx=(6, 2))
        for _w in (_hdr, self._think_arrow):
            _w.bind("<Button-1>", lambda _e: self._toggle_think())

        # Scrollable text area for thinking steps
        think_text_frame = tk.Frame(self.think_container, bg='#F4F7FA')
        think_text_frame.pack(fill=tk.X, padx=4, pady=(0, 4))

        self.stream_text = tk.StringVar(value="")
        self._stream_buffer = []

        self.thinking_text = tk.Text(
            think_text_frame,
            height=self.THINK_MIN_HEIGHT,
            font=('Microsoft YaHei', 10),
            bg='#F4F7FA', fg='#2D3436',
            relief='flat', padx=8, pady=6,
            state='disabled', wrap=tk.WORD)
        think_scroll = ttk.Scrollbar(
            think_text_frame, orient='vertical',
            command=self.thinking_text.yview)
        self.thinking_text.configure(yscrollcommand=think_scroll.set)

        self.thinking_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        think_scroll.pack(side=tk.RIGHT, fill=tk.Y)

        # ── Mouse wheel: scroll thinking text only (stop propagation) ──
        def _on_think_mousewheel(event):
            """Scroll the thinking text widget; do NOT bubble to chat canvas."""
            self.thinking_text.yview_scroll(
                int(-1 * (event.delta / 120)), 'units')
            return 'break'  # stop event propagation

        def _on_think_enter(event):
            # Unbind the global canvas scroll while mouse is over this widget
            self.gui.chat_canvas.unbind_all('<MouseWheel>')

        def _on_think_leave(event):
            # Re-bind global canvas scroll when mouse leaves
            self.gui.chat_canvas.bind_all(
                '<MouseWheel>', self.gui._on_mousewheel)

        self.thinking_text.bind('<Enter>', _on_think_enter)
        self.thinking_text.bind('<Leave>', _on_think_leave)
        # Also bind on the scrollbar
        think_scroll.bind('<Enter>', _on_think_enter)
        think_scroll.bind('<Leave>', _on_think_leave)
        # Windows mouse wheel
        self.thinking_text.bind('<MouseWheel>', _on_think_mousewheel)
        # Linux mouse wheel (buttons 4/5)
        self.thinking_text.bind('<Button-4>',
            lambda e: self.thinking_text.yview_scroll(-1, 'units'))
        self.thinking_text.bind('<Button-5>',
            lambda e: self.thinking_text.yview_scroll(1, 'units'))

        # Tag styles
        self.thinking_text.tag_configure(
            'step_icon', font=('Segoe UI Emoji', 12))
        self.thinking_text.tag_configure(
            'step_title', font=('Microsoft YaHei', 10),
            foreground='#4A5B6A', spacing3=4)
        self.thinking_text.tag_configure(
            'step_detail', font=('Microsoft YaHei', 9),
            foreground='#616161', lmargin1=20, lmargin2=20, spacing1=2)
        self.thinking_text.tag_configure(
            'step_done', font=('Microsoft YaHei', 9),
            foreground='#33607F', lmargin1=20, lmargin2=20)
        self.thinking_text.tag_configure(
            'step_error', font=('Microsoft YaHei', 9, 'bold'),
            foreground='#C62828', lmargin1=20, lmargin2=20)
        self.thinking_text.tag_configure(
            'separator', font=('Microsoft YaHei', 1),
            foreground='#DEE4EA', spacing1=4, spacing3=4)

        self.think_container.pack(fill=tk.X, padx=4, pady=(2, 0))

        # ---- Collapse button (visible when panel is hidden) ----
        self.think_expand_btn = tk.Button(
            self,
            text="📋 展开思考过程  ▼",
            font=('Microsoft YaHei', 10, 'bold'),
            bg='#E8F0F7', fg='#45607A',
            activebackground='#DCE6F0', activeforeground='#37516B',
            relief='groove', bd=2,
            cursor='hand2',
            padx=16, pady=6,
            command=self._expand,
        )
        # Hidden initially (panel starts visible)

        # ---- Result area placeholder (filled later) ----
        self.result_area = ttk.Frame(self)
        self.result_area.pack(fill=tk.X, padx=4, pady=(2, 4))

        # ---- Block separator ----
        ttk.Separator(self, orient='horizontal').pack(
            fill=tk.X, padx=4, pady=(2, 0))

    # ------------------------------------------------------------------
    # Thinking steps
    # ------------------------------------------------------------------

    def add_thinking_step(self, icon, title, detail="", status="info"):
        """Thread-safe: add a step to this block's thinking panel.
        The text widget auto-grows from MIN_HEIGHT up to MAX_HEIGHT;
        beyond that the scrollbar takes over."""

        def _add():
            try:
                if not self.thinking_text.winfo_exists():
                    return
                self.thinking_text.configure(state='normal')

                # DeepSeek 式时间线：轻留白代替粗分割线
                current = self.thinking_text.get('1.0', tk.END).strip()
                if current:
                    self.thinking_text.insert(tk.END, '\n', 'separator')

                # Icon + title
                self.thinking_text.insert(tk.END, f"{icon}  ", 'step_icon')
                self.thinking_text.insert(tk.END, f"{title}\n", 'step_title')

                # Detail
                if detail:
                    tag = ('step_done' if status == 'done'
                           else 'step_error' if status == 'error'
                           else 'step_detail')
                    self.thinking_text.insert(tk.END, f"{detail}\n", tag)

                # Auto-resize: count actual lines, clamp between min and max
                lines = int(self.thinking_text.index('end-1c').split('.')[0])
                new_height = max(self.THINK_MIN_HEIGHT,
                                 min(lines, self.THINK_MAX_HEIGHT))
                self.thinking_text.configure(height=new_height)

                self.thinking_text.see(tk.END)
                self.thinking_text.configure(state='disabled')

                self.gui._update_scroll_region()
            except Exception:
                pass

        try:
            self.gui.root.after(0, _add)
        except (tk.TclError, RuntimeError):
            pass

    # ------------------------------------------------------------------
    # Result
    # ------------------------------------------------------------------

    def show_result(self, sql, message, rows, columns, success=True, chart_images=None):
        """Display query result below the thinking panel."""
        self._last_rows = rows
        self._last_columns = columns

        def _show():
            self.mark_thinking_done()   # DeepSeek 式：出结果即定格用时并折叠
            for w in self.result_area.winfo_children():
                w.destroy()

            # Display chart images if any
            if chart_images:
                for img_path in chart_images:
                    try:
                        from PIL import Image, ImageTk
                        img = Image.open(img_path)
                        # Resize to fit width
                        max_w = 700
                        if img.width > max_w:
                            ratio = max_w / img.width
                            new_h = int(img.height * ratio)
                            img = img.resize((max_w, new_h), Image.LANCZOS)
                        photo = ImageTk.PhotoImage(img)
                        img_label = tk.Label(self.result_area, image=photo, bg='white')
                        img_label.image = photo  # keep reference
                        img_label.pack(pady=4)
                    except Exception as e:
                        tk.Label(self.result_area,
                                 text=f"??: {img_path} (????, ?????)",
                                 font=('Microsoft YaHei', 9), fg='#66788A',
                                 bg='white').pack(pady=4)

            if sql:
                sql_frame = tk.Frame(self.result_area, bg='#EDF2F7')
                sql_frame.pack(fill=tk.X)

                # Format once — displayed AND copied in canonical form
                sql_formatted = format_sql(sql)
                n_lines = sql_formatted.count('\n') + 1

                # Header row: "SQL:" title + copy button
                sql_head = tk.Frame(sql_frame, bg='#EDF2F7')
                sql_head.pack(fill=tk.X, padx=8, pady=(6, 0))
                tk.Label(sql_head, text="SQL:",
                         font=('Microsoft YaHei', 9, 'bold'),
                         fg='#4A6072', bg='#EDF2F7').pack(side=tk.LEFT)
                tk.Button(sql_head, text="复制", font=('Microsoft YaHei', 7),
                          relief='flat', bg='#DCE6F0', cursor='hand2',
                          command=lambda: self._copy(sql_formatted)).pack(
                          side=tk.RIGHT)

                # Full statement, one major clause per line
                sql_box = tk.Frame(sql_frame, bg='#EDF2F7')
                sql_box.pack(fill=tk.X, padx=8, pady=(2, 6))
                sql_text = tk.Text(sql_box, height=min(n_lines, 20),
                                   font=('Consolas', 9),
                                   fg='#4A6072', bg='#EDF2F7',
                                   relief='flat', wrap=tk.WORD,
                                   padx=4, pady=2)
                sql_text.insert('1.0', sql_formatted)
                sql_text.config(state='disabled')
                sql_text.pack(side=tk.LEFT, fill=tk.X, expand=True)
                if n_lines > 20:
                    sql_vsb = ttk.Scrollbar(sql_box, orient='vertical',
                                            command=sql_text.yview)
                    sql_text.configure(yscrollcommand=sql_vsb.set)
                    sql_vsb.pack(side=tk.RIGHT, fill=tk.Y)

                    # ── Mouse wheel: scroll SQL text only ──
                    def _on_sql_mousewheel(event, _t=sql_text):
                        _t.yview_scroll(
                            int(-1 * (event.delta / 120)), 'units')
                        return 'break'

                    def _on_sql_enter(event):
                        self.gui.chat_canvas.unbind_all('<MouseWheel>')

                    def _on_sql_leave(event):
                        self.gui.chat_canvas.bind_all(
                            '<MouseWheel>', self.gui._on_mousewheel)

                    for w in (sql_text, sql_vsb):
                        w.bind('<Enter>', _on_sql_enter)
                        w.bind('<Leave>', _on_sql_leave)
                        w.bind('<MouseWheel>', _on_sql_mousewheel)

            if rows is not None and columns is not None and len(rows) > 0:
                self._build_result_table(rows, columns, message)
            else:
                self._build_result_text(message, success)

            self.gui._update_scroll_region()

        self.gui.root.after(0, _show)

    def _build_result_table(self, rows, columns, message):
        table_outer = tk.Frame(self.result_area, bg='#EAF1F6')
        table_outer.pack(fill=tk.X)

        hdr = tk.Frame(table_outer, bg='#EAF1F6')
        hdr.pack(fill=tk.X, padx=8, pady=(4, 0))
        tk.Label(hdr, text=f"结果：{len(rows)} 条记录",
                 font=('Microsoft YaHei', 9, 'bold'),
                 fg='#33607F', bg='#EAF1F6').pack(side=tk.LEFT)
        btn_frame = tk.Frame(hdr, bg='#EAF1F6')
        btn_frame.pack(side=tk.RIGHT)
        tk.Button(btn_frame, text="🔍 放大", font=('Microsoft YaHei', 8),
                  relief='flat', bg='#D8E4EE', cursor='hand2', padx=6,
                  command=lambda: self._zoom_table(rows, columns)).pack(
                  side=tk.RIGHT, padx=2)
        tk.Button(btn_frame, text="📥 导出", font=('Microsoft YaHei', 8),
                  relief='flat', bg='#D8E4EE', cursor='hand2', padx=6,
                  command=lambda: self._export(rows, columns)).pack(
                  side=tk.RIGHT, padx=2)

        tree_frame = tk.Frame(table_outer, bg='white')
        tree_frame.pack(fill=tk.X, padx=8, pady=4)
        tree_height = min(len(rows), 20) if len(rows) <= 20 else 18
        self.tree = ttk.Treeview(tree_frame, show='headings', height=tree_height)
        self.tree['columns'] = [str(c) for c in columns]
        for col in columns:
            self.tree.heading(col, text=str(col))
            self.tree.column(col, width=100, anchor='center')
        for row in rows:
            self.tree.insert('', tk.END, values=[str(v) for v in row])
        tree_vsb = ttk.Scrollbar(tree_frame, orient='vertical', command=self.tree.yview)
        self.tree.configure(yscrollcommand=tree_vsb.set)
        tree_hsb = ttk.Scrollbar(tree_frame, orient='horizontal', command=self.tree.xview)
        self.tree.configure(xscrollcommand=tree_hsb.set)
        self.tree.grid(row=0, column=0, sticky='nsew')
        tree_vsb.grid(row=0, column=1, sticky='ns')
        tree_hsb.grid(row=1, column=0, sticky='ew')
        tree_frame.grid_rowconfigure(0, weight=1)
        tree_frame.grid_columnconfigure(0, weight=1)

        # ── Stop mousewheel propagation: scroll table only ──
        def _on_tree_mousewheel(event):
            self.tree.yview_scroll(int(-1 * (event.delta / 120)), 'units')
            return 'break'
        def _on_tree_enter(event):
            self.gui.chat_canvas.unbind_all('<MouseWheel>')
        def _on_tree_leave(event):
            self.gui.chat_canvas.bind_all('<MouseWheel>', self.gui._on_mousewheel)

        for w in (self.tree, tree_vsb, tree_hsb):
            w.bind('<Enter>', _on_tree_enter)
            w.bind('<Leave>', _on_tree_leave)
        self.tree.bind('<MouseWheel>', _on_tree_mousewheel)
        tree_vsb.bind('<MouseWheel>', _on_tree_mousewheel)
        tree_hsb.bind('<MouseWheel>', _on_tree_mousewheel)

    def _typewriter_animate(self, label, text, index=0, speed=20):
        if index < len(text):
            label.config(text=text[:index+1])
            self.gui.root.after(speed, lambda: self._typewriter_animate(
                label, text, index+1, speed))
        else:
            self.gui._update_scroll_region()

    def _build_result_text(self, message, success=True):
        bg_color = '#EAF1F6' if success else '#FFEBEE'
        fg_color = '#000000' if success else '#C62828'   # 答案纯黑，与灰色思考流拉开层次
        msg_frame = tk.Frame(self.result_area, bg=bg_color)
        msg_frame.pack(fill=tk.X)
        msg_text = tk.Text(msg_frame, height=min(message.count('\n') + 3, 20),
                           font=('Microsoft YaHei', 12),   # 答案明显大于思考步骤（9~10）
                           bg=bg_color, fg=fg_color,
                           relief='flat', padx=10, pady=8, wrap=tk.WORD)
        msg_text.insert('1.0', message)
        msg_text.config(state='disabled')
        msg_text.pack(fill=tk.X)

    # ------------------------------------------------------------------
    # Collapse / expand
    # ------------------------------------------------------------------

    def mark_thinking_done(self):
        """DeepSeek 式收尾：标题定格为"已深度思考（用时 N 秒）"并自动折叠。幂等。"""
        if self._think_done:
            return
        self._think_done = True
        secs = max(1, int(time.time() - self._think_started))
        label = f"✦ 已深度思考（用时 {secs} 秒）"
        try:
            self._think_header_var.set(label)
            self.think_expand_btn.configure(text=label + "  ▸")
        except tk.TclError:
            return
        if self.thinking_visible:
            self._collapse()

    def _toggle_think(self):
        if self.thinking_visible:
            self._collapse()
        else:
            self._expand()

    def _collapse(self):
        self.think_container.pack_forget()
        try:
            self._think_arrow.configure(text="▸")
        except tk.TclError:
            pass
        self.think_expand_btn.pack(fill=tk.X, padx=4, pady=(2, 0),
                                   before=self.result_area)
        self.thinking_visible = False
        self.gui._update_scroll_region()

    def _expand(self):
        self.think_expand_btn.pack_forget()
        self.think_container.pack(fill=tk.X, padx=4, pady=(2, 0),
                                  before=self.result_area)
        self.thinking_visible = True
        try:
            self._think_arrow.configure(text="▾")
        except tk.TclError:
            pass
        self.gui._update_scroll_region()

    # ------------------------------------------------------------------
    # Copy / export / zoom
    # ------------------------------------------------------------------

    def _copy(self, text):
        self.winfo_toplevel().clipboard_clear()
        self.winfo_toplevel().clipboard_append(text)

    def _export(self, rows, columns):
        fp = filedialog.asksaveasfilename(
            parent=self, defaultextension=".csv",
            filetypes=[("CSV 文件", "*.csv")])
        if fp:
            with open(fp, 'w', newline='', encoding='utf-8-sig') as f:
                w = csv.writer(f)
                w.writerow(list(columns))
                for row in rows:
                    w.writerow(row)
            messagebox.showinfo("提示", f"已导出到 {fp}", parent=self)

    def _zoom_table(self, rows, columns):
        popup = tk.Toplevel(self)
        popup.title(f"查询结果 — {len(rows)} 条 · {len(columns)} 列")
        popup.transient(self.winfo_toplevel())

        toolbar = ttk.Frame(popup, padding=(8, 6))
        toolbar.pack(fill=tk.X)
        ttk.Label(toolbar, text=f"共 {len(rows)} 条记录，{len(columns)} 列",
                  font=('Microsoft YaHei', 10, 'bold')).pack(side=tk.LEFT)
        btn_bar = ttk.Frame(toolbar)
        btn_bar.pack(side=tk.RIGHT)
        tk.Button(btn_bar, text="📥 导出 CSV",
                  command=lambda: self._export(rows, columns),
                  font=('Microsoft YaHei', 9), relief='flat',
                  bg='#EAF1F6', fg='#33607F', cursor='hand2',
                  padx=10, pady=2).pack(side=tk.RIGHT, padx=2)
        tk.Button(btn_bar, text="✕ 关闭 (Esc)", command=popup.destroy,
                  font=('Microsoft YaHei', 9), relief='flat',
                  bg='#E6EBF0', cursor='hand2', padx=10, pady=2).pack(
                  side=tk.RIGHT)

        col_strs = [str(c) for c in columns]
        all_vals = [col_strs] + [[str(v) for v in row] for row in rows]

        def _disp_width(s):
            w = 0
            for ch in s:
                w += 2 if '一' <= ch <= '鿿' or '　' <= ch <= '〿' else 1
            return w

        col_widths = []
        for ci in range(len(col_strs)):
            mw = max(_disp_width(row[ci]) for row in all_vals)
            col_widths.append(mw + 3)

        lines = []
        for row_vals in all_vals:
            cells = []
            for ci, val in enumerate(row_vals):
                w = _disp_width(val)
                pad = col_widths[ci] - w
                cells.append(val + ' ' * max(pad, 0))
            lines.append(''.join(cells))
        sep = ''.join('─' * cw for cw in col_widths)
        lines.insert(1, sep)

        table_text = tk.Text(popup, font=('Consolas', 11),
                             bg='white', fg='#2D3436',
                             relief='flat', padx=12, pady=12, wrap=tk.NONE)
        table_text.insert('1.0', '\n'.join(lines))
        table_text.tag_add('header', '1.0', '2.0')
        table_text.tag_configure('header', font=('Consolas', 11, 'bold'),
                                 foreground='#4A6B8A')
        table_text.config(state='disabled')

        vsb = ttk.Scrollbar(popup, orient='vertical', command=table_text.yview)
        hsb = ttk.Scrollbar(popup, orient='horizontal', command=table_text.xview)
        table_text.configure(yscrollcommand=vsb.set, xscrollcommand=hsb.set)
        table_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True,
                        padx=(8, 0), pady=(0, 4))
        vsb.pack(side=tk.RIGHT, fill=tk.Y, pady=(0, 4))
        hsb.pack(side=tk.BOTTOM, fill=tk.X, padx=8)

        popup.bind('<Escape>', lambda e: popup.destroy())
        try:
            popup.state('zoomed')
        except Exception:
            sw = popup.winfo_screenwidth()
            sh = popup.winfo_screenheight()
            popup.geometry(f"{sw}x{sh}+0+0")


# ============================================================================
# ResultCard — a single query result in the scroll area (simplified)
# ============================================================================

class ResultCard(ttk.Frame):
    """Shows one query's result: SQL + data table or text summary.
    Kept for backward compatibility with _export_csv and zoom functionality."""

    def __init__(self, parent, question, sql, message, rows, columns):
        super().__init__(parent)
        self.sql = sql
        self.rows = rows
        self.columns = columns
        self._build(question, message)

    def _build(self, question, message):
        # ---- Question (compact) ----
        q_frame = tk.Frame(self, bg='#E9EFF6')
        q_frame.pack(fill=tk.X, padx=4, pady=(4, 0))
        tk.Label(q_frame, text=question, font=('Microsoft YaHei', 10),
                 fg='#45607A', bg='#E9EFF6', anchor='w', justify='left',
                 wraplength=700, padx=10, pady=6).pack(fill=tk.X)

        # ---- SQL (full statement, one major clause per line, copyable) ----
        if self.sql:
            sql_formatted = format_sql(self.sql)
            n_lines = sql_formatted.count('\n') + 1

            sql_frame = tk.Frame(self, bg='#EDF2F7')
            sql_frame.pack(fill=tk.X, padx=4)

            sql_head = tk.Frame(sql_frame, bg='#EDF2F7')
            sql_head.pack(fill=tk.X, padx=8, pady=(6, 0))
            tk.Label(sql_head, text="SQL:",
                     font=('Microsoft YaHei', 9, 'bold'),
                     fg='#4A6072', bg='#EDF2F7').pack(side=tk.LEFT)
            tk.Button(sql_head, text="复制", font=('Microsoft YaHei', 7),
                      relief='flat', bg='#DCE6F0', cursor='hand2',
                      command=lambda: self._copy(sql_formatted)).pack(side=tk.RIGHT)

            sql_box = tk.Frame(sql_frame, bg='#EDF2F7')
            sql_box.pack(fill=tk.X, padx=8, pady=(2, 6))
            sql_text = tk.Text(sql_box, height=min(n_lines, 20),
                               font=('Consolas', 9),
                               fg='#4A6072', bg='#EDF2F7',
                               relief='flat', wrap=tk.WORD,
                               padx=4, pady=2)
            sql_text.insert('1.0', sql_formatted)
            sql_text.config(state='disabled')
            sql_text.pack(side=tk.LEFT, fill=tk.X, expand=True)
            if n_lines > 20:
                sql_vsb = ttk.Scrollbar(sql_box, orient='vertical',
                                        command=sql_text.yview)
                sql_text.configure(yscrollcommand=sql_vsb.set)
                sql_vsb.pack(side=tk.RIGHT, fill=tk.Y)

        # ---- Result content ----
        if self.rows is not None and self.columns is not None and len(self.rows) > 0:
            self._build_table()
        else:
            # Text-only result
            msg_frame = tk.Frame(self, bg='#EAF1F6')
            msg_frame.pack(fill=tk.X, padx=4)
            msg_text = tk.Text(msg_frame, height=min(message.count('\n') + 3, 20),
                               font=('Microsoft YaHei', 10),
                               bg='#EAF1F6', fg='#274B63',
                               relief='flat', padx=10, pady=8, wrap=tk.WORD)
            msg_text.insert('1.0', message)
            msg_text.config(state='disabled')
            msg_text.pack(fill=tk.X)

        # ---- Separator ----
        ttk.Separator(self, orient='horizontal').pack(fill=tk.X, padx=4, pady=(6, 2))

    def _build_table(self):
        table_outer = tk.Frame(self, bg='#EAF1F6')
        table_outer.pack(fill=tk.X, padx=4)

        # Header with stats
        hdr = tk.Frame(table_outer, bg='#EAF1F6')
        hdr.pack(fill=tk.X, padx=8, pady=(4, 0))
        tk.Label(hdr, text=f"结果：{len(self.rows)} 条记录",
                 font=('Microsoft YaHei', 9, 'bold'),
                 fg='#33607F', bg='#EAF1F6').pack(side=tk.LEFT)
        btn_frame = tk.Frame(hdr, bg='#EAF1F6')
        btn_frame.pack(side=tk.RIGHT)
        tk.Button(btn_frame, text="🔍 放大", font=('Microsoft YaHei', 8),
                  relief='flat', bg='#D8E4EE', cursor='hand2', padx=6,
                  command=self._zoom_table).pack(side=tk.RIGHT, padx=2)
        tk.Button(btn_frame, text="📥 导出", font=('Microsoft YaHei', 8),
                  relief='flat', bg='#D8E4EE', cursor='hand2', padx=6,
                  command=self._export).pack(side=tk.RIGHT, padx=2)

        # Treeview — fixed height + own scrollbar
        tree_frame = tk.Frame(table_outer, bg='white')
        tree_frame.pack(fill=tk.X, padx=8, pady=4)
        tree_height = min(len(self.rows), 20) if len(self.rows) <= 20 else 18
        self.tree = ttk.Treeview(tree_frame, show='headings', height=tree_height)
        self.tree['columns'] = [str(c) for c in self.columns]
        for col in self.columns:
            self.tree.heading(col, text=str(col))
            self.tree.column(col, width=100, anchor='center')
        for row in self.rows:
            self.tree.insert('', tk.END, values=[str(v) for v in row])
        tree_vsb = ttk.Scrollbar(tree_frame, orient='vertical', command=self.tree.yview)
        self.tree.configure(yscrollcommand=tree_vsb.set)
        tree_hsb = ttk.Scrollbar(tree_frame, orient='horizontal', command=self.tree.xview)
        self.tree.configure(xscrollcommand=tree_hsb.set)
        self.tree.grid(row=0, column=0, sticky='nsew')
        tree_vsb.grid(row=0, column=1, sticky='ns')
        tree_hsb.grid(row=1, column=0, sticky='ew')
        tree_frame.grid_rowconfigure(0, weight=1)
        tree_frame.grid_columnconfigure(0, weight=1)

        # Stop mousewheel propagation — scroll table only
        def _on_tree_mousewheel(event):
            self.tree.yview_scroll(int(-1 * (event.delta / 120)), 'units')
            return 'break'

    def _copy(self, text):
        self.winfo_toplevel().clipboard_clear()
        self.winfo_toplevel().clipboard_append(text)

    def _export(self):
        from tkinter import filedialog
        import csv as _csv
        fp = filedialog.asksaveasfilename(
            parent=self, defaultextension=".csv",
            filetypes=[("CSV 文件", "*.csv")]
        )
        if fp:
            with open(fp, 'w', newline='', encoding='utf-8-sig') as f:
                w = _csv.writer(f)
                w.writerow(list(self.columns))
                for row in self.rows:
                    w.writerow(row)
            messagebox.showinfo("提示", f"已导出到 {fp}", parent=self)

    def _zoom_table(self):
        popup = tk.Toplevel(self)
        popup.title(f"查询结果 — {len(self.rows)} 条 · {len(self.columns)} 列")
        popup.transient(self.winfo_toplevel())

        # Toolbar
        toolbar = ttk.Frame(popup, padding=(8, 6))
        toolbar.pack(fill=tk.X)
        ttk.Label(toolbar, text=f"共 {len(self.rows)} 条记录，{len(self.columns)} 列",
                  font=('Microsoft YaHei', 10, 'bold')).pack(side=tk.LEFT)
        btn_bar = ttk.Frame(toolbar)
        btn_bar.pack(side=tk.RIGHT)
        tk.Button(btn_bar, text="📥 导出 CSV", command=self._export,
                  font=('Microsoft YaHei', 9), relief='flat',
                  bg='#EAF1F6', fg='#33607F', cursor='hand2',
                  padx=10, pady=2).pack(side=tk.RIGHT, padx=2)
        tk.Button(btn_bar, text="✕ 关闭 (Esc)", command=popup.destroy,
                  font=('Microsoft YaHei', 9), relief='flat',
                  bg='#E6EBF0', cursor='hand2', padx=10, pady=2).pack(side=tk.RIGHT)

        # ── Build fixed-width table ──
        col_strs = [str(c) for c in self.columns]
        # Collect ALL values as strings (header + every data cell)
        all_vals = [col_strs]  # header row
        for row in self.rows:
            all_vals.append([str(v) for v in row])

        # Compute max display width per column (double-width for CJK)
        def _disp_width(s):
            w = 0
            for ch in s:
                w += 2 if '一' <= ch <= '鿿' or '　' <= ch <= '〿' else 1
            return w

        col_widths = []
        for ci in range(len(col_strs)):
            mw = max(_disp_width(row[ci]) for row in all_vals)
            col_widths.append(mw + 3)  # padding

        # Format rows with fixed-width padding
        lines = []
        for row_vals in all_vals:
            cells = []
            for ci, val in enumerate(row_vals):
                w = _disp_width(val)
                pad = col_widths[ci] - w
                cells.append(val + ' ' * max(pad, 0))
            lines.append(''.join(cells))

        # Insert separator after header
        sep = ''.join('─' * cw for cw in col_widths)
        lines.insert(1, sep)

        table_text = tk.Text(popup, font=('Consolas', 11),
                             bg='white', fg='#2D3436',
                             relief='flat', padx=12, pady=12,
                             wrap=tk.NONE)
        table_text.insert('1.0', '\n'.join(lines))
        # Bold the header row
        table_text.tag_add('header', '1.0', '2.0')
        table_text.tag_configure('header', font=('Consolas', 11, 'bold'),
                                 foreground='#4A6B8A')
        table_text.config(state='disabled')

        # Scrollbars
        vsb = ttk.Scrollbar(popup, orient='vertical', command=table_text.yview)
        hsb = ttk.Scrollbar(popup, orient='horizontal', command=table_text.xview)
        table_text.configure(yscrollcommand=vsb.set, xscrollcommand=hsb.set)

        table_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(8, 0), pady=(0, 4))
        vsb.pack(side=tk.RIGHT, fill=tk.Y, pady=(0, 4))
        hsb.pack(side=tk.BOTTOM, fill=tk.X, padx=8)

        # Keyboard shortcuts
        popup.bind('<Escape>', lambda e: popup.destroy())

        # ── Full-screen ──
        try:
            popup.state('zoomed')  # Windows maximize
        except Exception:
            sw = popup.winfo_screenwidth()
            sh = popup.winfo_screenheight()
            popup.geometry(f"{sw}x{sh}+0+0")


def normalize_clarifications(items):
    """把模型/澄清器给的原始条目收敛成"自然、通顺、可点选"的澄清卡。

    解决选项显示混乱：模型偶尔把 JSON、字典、SQL、长段落塞进 options——
    这里统一抽取人话文本、剔除代码味碎片、去重限量；
    prompt 同理（整段内嵌 JSON 时提取 question/prompt 字段）。"""
    import json as _json
    import re as _re
    out = []
    for raw in items or []:
        if isinstance(raw, str):
            raw = {"prompt": raw, "options": []}
        if not isinstance(raw, dict):
            continue
        prompt = raw.get("prompt") or raw.get("question") or ""
        if isinstance(prompt, dict):
            prompt = prompt.get("question") or prompt.get("prompt") or ""
        prompt = str(prompt).strip().strip('"').strip()
        if prompt.startswith("{") and ("question" in prompt or "prompt" in prompt):
            m = _re.search(r'"(?:question|prompt)"\s*:\s*"([^"]+)"', prompt)
            if m:
                prompt = m.group(1)
        prompt = _re.sub(r"\s+", " ", prompt).strip(' {}"')
        if not prompt:
            prompt = "请明确你的需求"

        opts, seen = [], set()
        options = raw.get("options")
        if isinstance(options, str):
            try:
                options = _json.loads(options)
            except ValueError:
                options = [s for s in _re.split(r"[\n;；]", options) if s.strip()]
        if isinstance(options, dict):
            options = list(options.values())
        for o in options or []:
            if isinstance(o, str):
                s = o.strip()
                if s.startswith("{") and s.endswith("}"):
                    try:
                        o = _json.loads(s)   # '{"label": "最近7天"}' 这类字符串先解包再抽 label
                    except ValueError:
                        pass
            text = ""
            if isinstance(o, dict):
                for key in ("label", "text", "option", "name", "choice",
                            "question", "description", "value"):
                    v = o.get(key)
                    if isinstance(v, str) and v.strip():
                        text = v.strip()
                        break
                else:
                    strs = [str(v).strip() for v in o.values()
                            if isinstance(v, str) and str(v).strip()]
                    text = "——".join(strs[:2]) if strs else ""
            elif isinstance(o, str):
                text = o.strip()
            text = text.strip().strip('"').strip("'").lstrip("-•* ").strip()
            if (not text or text[0] in "{[(" or text.startswith(("SELECT", "select"))
                    or '":"' in text or len(text) > 48):
                continue
            if text not in seen:
                seen.add(text)
                opts.append(text)
            if len(opts) >= 6:
                break
        out.append({"prompt": prompt, "options": opts})
    return out


# ============================================================================
# Main Application
# ============================================================================

class Text2SQLGUI:
    def __init__(self, root):
        self.root = root
        root.title("数桥 DataBridge —— 多平台数据助手")
        root.geometry("1050x780")
        root.minsize(900, 650)
        root.configure(bg='#F4F7FA')

        # 观感基座：现代扁平浅色主题（失败不影响功能）
        try:
            _st = ttk.Style(root)
            if 'clam' in _st.theme_names():
                _st.theme_use('clam')
            for _c in ('TFrame', 'TLabel', 'TLabelframe', 'TLabelframe.Label',
                       'TCheckbutton', 'TRadiobutton', 'TNotebook', 'TNotebook.Tab'):
                try:
                    _st.configure(_c, background='#F4F7FA')
                except tk.TclError:
                    pass
            _st.configure('TButton', padding=(8, 4), background='#FFFFFF',
                          bordercolor='#DEE4EA', relief='flat', focusthickness=0)
            _st.map('TButton', background=[('active', '#EAF2F8')])
            _st.configure('Treeview', rowheight=24, background='#FFFFFF',
                          fieldbackground='#FFFFFF', bordercolor='#DEE4EA')
            _st.configure('Treeview.Heading', background='#EAF1F6',
                          foreground='#33607F', relief='flat')
            _st.configure('TCombobox', fieldbackground='#FFFFFF',
                          background='#FFFFFF', arrowcolor='#45607A',
                          bordercolor='#DEE4EA')
        except Exception:  # noqa: BLE001 - 主题失败退回默认外观
            pass

        # Conversation state
        self.query_blocks = []   # QueryBlock instances for current session
        self.active_block = None  # the block currently receiving thinking steps
        self.agent_instance = None  # shared Agent for multi-turn conversation
        self._pending_history = []  # 切换模型时暂存对话历史，重建 Agent 后搬回去
        self._resume_thread_id = None  # 从"会话"列表里打开的历史线程
        self._welcome_frame = None  # 欢迎框只保留一个，避免清空对话后重复叠加

        # 每个问题一个 id：超时或清空后，旧后台线程的回调不能再改界面。
        self._processing = False
        self._active_query_id = 0
        self._closing = False

        # Settings
        self.history_file = os.path.join(os.path.dirname(__file__), "query_history.json")
        self.load_history()
        self.current_model = LLM_PROVIDER
        self.auto_collapse_thinking = tk.BooleanVar(value=False)  # "收起所有思考过程" 开关

        # Build UI
        self._create_widgets()
        self._setup_logging()
        self._init_backend()
        self._update_status()

        # Bindings
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        # Focus input
        self.input_text.focus_set()

    # ==================================================================
    # Backend Init
    # ==================================================================

    def _create_widgets(self):
        # ---- Top bar ----
        top = ttk.Frame(self.root, padding=(8, 6))
        top.pack(fill=tk.X)

        title = tk.Label(top, text="❄ 数桥 DataBridge",
                         font=('Microsoft YaHei', 15, 'bold'),
                         fg='#37474F', bg='#F4F7FA')
        title.pack(side=tk.LEFT)
        tk.Label(top, text="多平台按需取数 · 免配置 · 免弹窗",
                 font=('Microsoft YaHei', 9), fg='#7B8794', bg='#F4F7FA'
                 ).pack(side=tk.LEFT, padx=(10, 0), pady=(7, 0))
        tk.Frame(self.root, bg='#DEE4EA', height=1).pack(fill=tk.X)

        # Right controls
        ctrl = ttk.Frame(top)
        ctrl.pack(side=tk.RIGHT)

        self.model_var = tk.StringVar(value=self.current_model)
        model_menu = ttk.Combobox(ctrl, textvariable=self.model_var,
                                  values=['custom', 'ollama'],
                                  state='readonly', width=10)
        model_menu.pack(side=tk.LEFT, padx=3)
        model_menu.bind('<<ComboboxSelected>>', self._switch_model)

        ttk.Button(ctrl, text="➕ 新对话", command=self._clear_chat).pack(side=tk.LEFT, padx=3)
        ttk.Button(ctrl, text="🧹 清屏", command=self._clear_display_only).pack(side=tk.LEFT, padx=3)
        ttk.Button(ctrl, text="会话", command=self._show_threads_dialog).pack(side=tk.LEFT, padx=3)
        ttk.Button(ctrl, text="结果管理", command=self._show_results_dialog).pack(side=tk.LEFT, padx=3)
        ttk.Button(ctrl, text="重连数据库", command=self._reset_db).pack(side=tk.LEFT, padx=3)
        ttk.Button(ctrl, text="导出CSV", command=self._export_csv).pack(side=tk.LEFT, padx=3)

        ttk.Separator(ctrl, orient='vertical').pack(side=tk.LEFT, padx=6, fill=tk.Y)
        ttk.Checkbutton(ctrl, text="收起所有思考过程",
                        variable=self.auto_collapse_thinking).pack(side=tk.LEFT, padx=3)

        self.status_label = tk.Label(top, text="正在初始化……",
                                     font=('Microsoft YaHei', 8),
                                     fg='#7B8794', bg='#F4F7FA')
        self.status_label.pack(side=tk.RIGHT, padx=8)

        # ---- Main content area ----
        main = ttk.Frame(self.root)
        main.pack(fill=tk.BOTH, expand=True, padx=5)

        # Conversation canvas (scrollable)
        self.chat_canvas = tk.Canvas(main, bg='#F4F7FA', highlightthickness=0)
        scrollbar = ttk.Scrollbar(main, orient='vertical',
                                  command=self._canvas_yview)
        self.chat_frame = ttk.Frame(self.chat_canvas)

        self.chat_frame.bind('<Configure>',
                             lambda e: self.chat_canvas.configure(
                                 scrollregion=self.chat_canvas.bbox('all')))
        self._canvas_window_id = self.chat_canvas.create_window(
            (0, 0), window=self.chat_frame, anchor='nw',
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
        self._bottom_frame = bottom

        # 快捷提问已移除（老大要求）：输入区直接顶到底部
        self.dynamic_examples_frame = None

        # Input row
        input_row = ttk.Frame(bottom)
        input_row.pack(fill=tk.X)
        self._input_row_ref = input_row

        self.input_text = tk.Text(input_row, height=2, font=('Microsoft YaHei', 12),
                                  relief='solid', bd=1, padx=10, pady=6)
        self.input_text.pack(side=tk.LEFT, fill=tk.X, expand=True)

        # Enter to send, Shift+Enter for newline
        def _on_return(event):
            self._send_message()
            return 'break'  # suppress default newline

        def _on_shift_return(event):
            self.input_text.insert(tk.INSERT, '\n')
            return 'break'

        self.input_text.bind('<Return>', _on_return)
        self.input_text.bind('<Shift-Return>', _on_shift_return)

        self.send_btn = tk.Button(input_row, text="发送", font=('Microsoft YaHei', 11, 'bold'),
                                  bg='#37474F', fg='white', padx=16, pady=4,
                                  relief='flat', cursor='hand2',
                                  command=self._send_message)
        self.send_btn.pack(side=tk.RIGHT, padx=(6, 0))

    def _init_backend(self):
        """Non-blocking backend init.  LLM / clarifier / fewshot init
        immediately.  Embedding model and database connection are deferred
        until after the user connects, to avoid GIL contention freezing
        the Tkinter event loop on Windows."""
        self.db = None
        self.llm = LLMAPI()
        self.clarifier = Clarifier(self.llm)
        self.fewshot = DynamicFewShot(load_embedder=False)
        self.linker = None
        self._embedding_status = "idle"      # not loading yet

        # 启动后台初始化（永不弹密码/选库窗）
        self._startup_connect_job = self.root.after(300, self._connect_databases)

    def _connect_databases(self):
        """后台初始化数据面，不弹任何窗口；取数一律按需（路径/网址由对话提供）。"""

        def _worker():
            mdb = None
            try:
                from src.config import DATABASES as _cfg
                from src.database import MultiDatabase
                # 即使没有配置也建一个空注册表：attach_sqlite 现场挂载需要它
                mdb = MultiDatabase(list(_cfg) if _cfg else [])
            except Exception as exc:  # noqa: BLE001 - 建连失败仍回主线程提示
                logging.warning("数据库初始化失败：%s", exc)
            self._post_ui(lambda: self._apply_connected(mdb))

        threading.Thread(target=_worker, daemon=True).start()

    def _apply_connected(self, mdb):
        """应用连接结果（同步核心，便于测试）：设置 db、按需取数引导、启动嵌入加载。"""
        if mdb is None:
            self._update_status()
            self.status_label.config(
                text="⚠ 数据库初始化异常（不影响网页/文件/挂载取数，详见日志）")
            return
        self.db = mdb
        threading.Thread(target=self._reload_linker, daemon=True).start()
        self._update_status()
        self._refresh_dynamic_examples()
        db_count = sum(1 for d in self.db.list_databases() if d['connected'])
        logging.info("自动连接完成：%d 个数据库", db_count)
        try:
            from src.config import LLM_ENV_NAMES, get_llm_credentials
            if not db_count:
                self.status_label.config(
                    text="按需取数：SQLite 发路径，网站发网址或关键词")
                self._note_bubble(
                    "💡 随便问：查文件/SQLite 发路径，查网站给网址或关键词。")
            if not get_llm_credentials()["api_key"]:
                self.status_label.config(
                    text=f"🔑 设置好 {LLM_ENV_NAMES[0]} 环境变量并重启后，即可开始对话")
        except Exception:  # noqa: BLE001
            pass
        # 嵌入模型惰性启动：见 _maybe_start_embedding（避免下载风暴与窗口抢 GIL 造成启动卡顿）
        self._maybe_start_embedding()

    def _maybe_start_embedding(self):
        """仅当存在真正可用的数据源（已连库或平台源）时才启动 embedding 加载。

        启动早期、或配置指向不存在的库时保持 idle——否则 sentence-transformers
        的联网校验 + torch 导入会和 Tkinter 主循环抢 GIL，窗口直接卡死几十秒。
        每次发消息也会重试一次，attach_sqlite 挂载成功后自然补上。"""
        if self._embedding_status != "idle" or self.db is None:
            return
        try:
            from src.config import PLATFORM_SOURCES
            usable = bool(PLATFORM_SOURCES) or any(
                d.get("connected") for d in self.db.list_databases())
        except Exception:  # noqa: BLE001
            usable = False
        if not usable:
            return
        self._embedding_status = "loading"
        threading.Thread(target=self._load_embedding, daemon=True).start()
        self._poll_embedding()

    def _load_embedding(self):
        logging.info("正在后台加载语义模型……")
        try:
            self.fewshot.load_embedder()
            self._embedding_status = "ready" if self.fewshot.is_ready else "degraded"
        except Exception as e:
            self._embedding_status = "degraded"
            self.fewshot.embedder_error = str(e)
        # After loading, refresh dynamic examples from the main thread
        self.root.after(0, self._refresh_dynamic_examples)

    def _poll_embedding(self):
        """Periodically check if embedding model has loaded, then init linker."""
        if self._embedding_status == "loading":
            self.root.after(500, self._poll_embedding)
        else:
            self._reload_linker()
            self._update_status()


    def _add_welcome(self):
        # 重复调用时先移除旧欢迎框，保证聊天区里始终只有一个。
        if self._welcome_frame is not None:
            try:
                if self._welcome_frame.winfo_exists():
                    self._welcome_frame.destroy()
            except tk.TclError:
                pass
            self._welcome_frame = None

        welcome = ttk.Frame(self.chat_frame)
        welcome.pack(fill=tk.X, padx=10, pady=20)
        self._welcome_frame = welcome

        msg = tk.Label(welcome,
                       text="👋 你好，我是数桥。直接说需求就行——"
                            "查文件/SQLite 发路径，查网站给网址或关键词，免配置。",
                       font=('Microsoft YaHei', 11),
                       fg='#5A6B7A', bg='#F4F7FA', justify='left')
        msg.pack(anchor='w')

    def _note_bubble(self, text: str) -> None:
        """在聊天区追加一条系统提示气泡：不弹窗、不打断输入。"""
        try:
            frame = ttk.Frame(self.chat_frame)
            frame.pack(fill=tk.X, padx=10, pady=4)
            lbl = tk.Label(frame, text=text, font=('Microsoft YaHei', 10),
                           fg='#45607A', bg='#EAF2F8', justify='left', anchor='w',
                           padx=10, pady=6, wraplength=760)
            lbl.pack(fill=tk.X)
            self.root.after(120, lambda: self.chat_canvas.yview_moveto(1.0))
        except (tk.TclError, RuntimeError):
            pass

    # ------------------------------------------------------------------
    # 链接小面板：AI 索要"具体页面/接口链接"时，在发送栏上方就地输入
    # ------------------------------------------------------------------
    _LINK_ASK_RE = re.compile(
        r"(?:链接|网址|URL|url)[^。！？\n]{0,14}(?:发|贴|粘贴|提供|给我|放进|发到)"
        r"|(?:把|请|可以)?[^。！？\n]{0,12}(?:发|粘贴|提供|给我)[^。！？\n]{0,10}(?:链接|网址|URL|url)")

    def _maybe_offer_link_panel(self, text):
        """模型回话里在要链接 → 弹出面板；纯 GUI 逻辑，不改对话内容。"""
        try:
            if not text or not self._LINK_ASK_RE.search(str(text)):
                return
            self._show_link_panel(str(text))
        except (tk.TclError, RuntimeError):
            pass

    def _show_link_panel(self, hint):
        parent = getattr(self, "_bottom_frame", None)
        ref = getattr(self, "_input_row_ref", None)
        if parent is None or ref is None or not parent.winfo_exists():
            return
        if getattr(self, "_link_panel", None) is None or not self._link_panel.winfo_exists():
            panel = tk.Frame(parent, bg='#EAF2F8')
            tk.Frame(panel, bg='#DEE4EA', height=1).pack(fill=tk.X)
            row = tk.Frame(panel, bg='#EAF2F8')
            row.pack(fill=tk.X, padx=8, pady=7)
            self._link_hint_var = tk.StringVar()
            tk.Label(row, textvariable=self._link_hint_var, bg='#EAF2F8',
                     fg='#37516B', font=('Microsoft YaHei', 9), anchor='w'
                     ).pack(side=tk.LEFT, padx=(2, 10))
            self._link_entry = tk.Entry(row, font=('Microsoft YaHei', 10),
                                        relief='solid', bd=1, width=48)
            self._link_entry.pack(side=tk.LEFT, fill=tk.X, expand=True)
            tk.Button(row, text="发送链接", command=self._send_link, bg='#45607A',
                      fg='white', relief='flat', padx=12, pady=2, cursor='hand2',
                      font=('Microsoft YaHei', 9, 'bold')).pack(side=tk.LEFT, padx=(8, 4))
            tk.Button(row, text="收起", command=self._hide_link_panel, bg='#DCE6F0',
                      fg='#37516B', relief='flat', padx=10, pady=2, cursor='hand2',
                      font=('Microsoft YaHei', 9)).pack(side=tk.LEFT)
            self._link_entry.bind("<Return>", lambda _e: self._send_link())
            self._link_panel = panel
        one = re.sub(r"\s+", " ", str(hint)).strip()
        if len(one) > 42:
            one = one[:42] + "…"
        self._link_hint_var.set(f"🔗 {one} —— 贴进来回车发送；若浏览器窗口还开着，贴完请关掉它")
        self._link_panel.pack(fill=tk.X, pady=(0, 2), before=ref)
        self._link_entry.delete(0, tk.END)
        self._link_entry.focus_set()

    def _hide_link_panel(self):
        p = getattr(self, "_link_panel", None)
        if p is not None:
            try:
                p.pack_forget()
            except tk.TclError:
                pass

    def _send_link(self):
        link = self._link_entry.get().strip()
        if not link:
            return
        self._hide_link_panel()
        self.input_text.insert("1.0", link)
        self._send_message()

    def _canvas_yview(self, *args):
        """统一 Canvas 滚动入口 — 所有滚动操作（滚轮/滚动条拖动/点击箭头）
        都通过此方法，确保滚动后强制重绘以避免 Windows 下的重影模糊。"""
        self.chat_canvas.yview(*args)
        # 关键：用 root.update_idletasks() 而非 canvas.update_idletasks()
        # root 级别能触发完整的窗口重绘链，解决 Windows GDI 渲染残留
        self.root.update_idletasks()

    def _bind_mousewheel(self, event):
        self.chat_canvas.bind_all('<MouseWheel>', self._on_mousewheel)

    def _unbind_mousewheel(self, event):
        self.chat_canvas.unbind_all('<MouseWheel>')

    def _on_mousewheel(self, event):
        # 滚轮滚动也走统一入口
        self._canvas_yview('scroll', int(-1 * (event.delta / 120)), 'units')

    def _on_canvas_configure(self, event):
        """Keep inner frame width synced with canvas width; refresh scroll region."""
        if hasattr(self, '_canvas_window_id'):
            self.chat_canvas.itemconfig(self._canvas_window_id, width=event.width)
        # 确保 scrollregion 总是最新，避免滚动出界/重影
        self.chat_canvas.configure(scrollregion=self.chat_canvas.bbox('all'))

    # ==================================================================
    # Logging
    # ==================================================================

    def _setup_logging(self):
        root_logger = logging.getLogger()
        root_logger.handlers.clear()
        handler = FileLogHandler()
        handler.setFormatter(logging.Formatter(
            '%(asctime)s [%(levelname)s] %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        ))
        root_logger.addHandler(handler)
        root_logger.setLevel(logging.INFO)

    # ==================================================================
    # Thinking step display (thread-safe, delegates to active QueryBlock)
    # ==================================================================

    def add_thinking_step(self, icon: str, title: str, detail: str = "",
                          status: str = "info"):
        """Add a human-readable step to the currently active QueryBlock.
        Thread-safe — can be called from any thread.
        """
        if self.active_block is not None:
            self.active_block.add_thinking_step(icon, title, detail, status)

    def _update_scroll_region(self):
        """Refresh the chat canvas scroll region after content changes."""
        def _refresh():
            self.chat_canvas.configure(
                scrollregion=self.chat_canvas.bbox('all'))
            self.root.update_idletasks()
        self.root.after(100, _refresh)

    # ==================================================================
    # Actions
    # ==================================================================

    def _update_status(self):
        model = self.model_var.get()
        base = {
            'custom': "自定义兼容接口",
            'ollama': "本地 Ollama",
        }.get(model, model)
        # Database info
        if self.db is None:
            db_info = " | ⚠️ 未连接数据库"
        elif hasattr(self.db, 'list_databases'):
            connected = sum(1 for d in self.db.list_databases() if d['connected'])
            total = len(self.db.databases)
            db_info = f" | 🗄️ {connected}/{total} 个数据库"
        elif self.db.connected:
            db_info = " | 🗄️ 已连接"
        else:
            db_info = " | ⚠️ 数据库未连接"
        # Embedding info
        if self._embedding_status == "idle":
            extra = ""
        elif self._embedding_status == "loading":
            extra = " | 语义模型加载中……"
        elif self._embedding_status == "degraded":
            extra = " | 语义功能已降级"
        else:
            extra = ""
        self.status_label.config(text=f"{base}{db_info}{extra}")

    def _switch_model(self, event=None):
        model = self.model_var.get()
        global LLM_PROVIDER
        LLM_PROVIDER = model
        # 同时写入环境变量，LLMAPI 创建时会读它
        os.environ["LLM_PROVIDER"] = model
        self.llm = LLMAPI()
        self.clarifier = Clarifier(self.llm)
        # 已存在的 Agent 内部持有旧的 LLM 实例，必须重建才能真正换模型；
        # 重建时把对话历史搬过去，避免多轮上下文丢失。
        if self.agent_instance is not None:
            self._resume_thread_id = (
                getattr(self.agent_instance, "thread_id", None)
                or self._resume_thread_id
            )
            self._pending_history = list(self.agent_instance.conversation_history)
            self.agent_instance = None
        self._update_status()
        logging.info("已切换到 %s（模型 %s）", model, self.llm.model)

    def _fill_input(self, text):
        self.input_text.delete('1.0', tk.END)
        self.input_text.insert('1.0', text)
        self._send_message()


    def _refresh_dynamic_examples(self):
        """快捷提问已移除；保留方法名兼容既有调用点（空操作）。"""
        return

    def _generate_smart_questions(self):
        """Analyze database and generate relevant example questions."""
        questions = []
        try:
            if self.db is not None and self.db.connected:
                tables = self.db.get_table_names()
            else:
                tables = []
        except Exception:
            tables = []

        if not tables:
            return ["查看所有表", "查看数据库结构"]

        # Find key tables
        has_orders = any('order' in t.lower() for t in tables)
        has_products = any('product' in t.lower() for t in tables)
        has_customers = any('customer' in t.lower() for t in tables)
        has_reviews = any('review' in t.lower() for t in tables)
        has_categories = any('categor' in t.lower() for t in tables)

        # Generate based on what's available
        if has_orders:
            questions.append("最近订单情况如何？")
        if has_customers and has_orders:
            questions.append("消费最高的客户是谁？")
        if has_products:
            questions.append("有哪些产品？销量如何？")
        if has_products and has_categories:
            questions.append("各分类下有多少产品？")
        if has_customers:
            questions.append("客户分布情况？")
        if has_reviews:
            questions.append("评分最高/最低的产品？")

        # Fallback: table list
        if not questions:
            for t in tables[:4]:
                questions.append(f"查看 {t} 表的数据")
        else:
            questions.append("查看所有表")

        return questions[:6]

    def _clear_display_only(self):
        """只清屏幕，不动记忆：对话历史与线程保留，下一轮仍能"基于上次结果"。"""
        for child in self.chat_frame.winfo_children():
            child.destroy()
        self.query_blocks.clear()
        self._welcome_frame = None
        self.active_block = None
        self._add_welcome()

    def _clear_chat(self):
        if self._processing:
            messagebox.showwarning(
                "查询进行中",
                "当前还有查询在运行，请等待它完成后再清空对话。",
            )
            return

        # 清空聊天区所有内容（查询块 + 欢迎框），避免欢迎框重复叠加。
        for child in self.chat_frame.winfo_children():
            child.destroy()
        self.query_blocks.clear()
        self._welcome_frame = None
        self.active_block = None
        self.agent_instance = None
        self._pending_history = []
        self._resume_thread_id = None
        self._add_welcome()
        logging.info("对话已清空")

    def _show_threads_dialog(self):
        """列出历史会话；双击后，下一次提问会接着该会话继续。"""
        try:
            threads = get_thread_store().list(30)
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("历史会话", f"读取会话失败：{exc}")
            return

        win = tk.Toplevel(self.root)
        win.title("历史会话")
        win.geometry("620x380")
        tk.Label(
            win,
            text="双击一个会话继续提问；选中后也可以删除。",
            font=('Microsoft YaHei', 10),
            fg='#3E4C59',
        ).pack(anchor='w', padx=10, pady=8)

        frame = ttk.Frame(win)
        frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=4)
        lb = tk.Listbox(frame, font=('Microsoft YaHei', 10))
        sb = ttk.Scrollbar(frame, orient='vertical', command=lb.yview)
        lb.config(yscrollcommand=sb.set)
        lb.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        sb.pack(side=tk.RIGHT, fill=tk.Y)

        self._thread_choices = threads
        for thread in threads:
            stamp = time.strftime('%m-%d %H:%M', time.localtime(thread.last_activity_at))
            lb.insert(tk.END, f"{stamp}  {thread.title or '未命名'}   ({thread.id})")

        if not threads:
            lb.insert(tk.END, "（还没有历史会话）")

        def _open(event=None):
            selection = lb.curselection()
            if not selection or not threads:
                return
            thread = threads[selection[0]]
            self._resume_thread_id = thread.id
            self.agent_instance = None
            self._pending_history = []
            logging.info("准备恢复会话 %s：%s", thread.id, thread.title)
            win.destroy()
            messagebox.showinfo(
                "历史会话",
                f"已选择：{thread.title or thread.id}\n下一次提问会接着这个会话继续。",
            )

        def _delete():
            selection = lb.curselection()
            if not selection or not threads:
                return
            index = selection[0]
            thread = threads[index]
            if not messagebox.askyesno(
                "删除会话",
                f"确定删除会话「{thread.title or thread.id}」吗？\n删除后无法恢复。",
            ):
                return

            try:
                ok = get_thread_store().delete(thread.id)
            except Exception as exc:  # noqa: BLE001
                messagebox.showerror("历史会话", f"删除失败：{exc}")
                return

            if not ok:
                messagebox.showinfo("历史会话", "该会话已经不存在。")

            # 如果删的是准备恢复或正在使用的会话，重置本地状态，
            # 避免下一次提问又把它写回数据库。
            if self._resume_thread_id == thread.id:
                self._resume_thread_id = None
            if getattr(self.agent_instance, "thread_id", None) == thread.id:
                self.agent_instance = None
                self._pending_history = []

            threads.pop(index)
            lb.delete(index)
            if threads:
                lb.selection_set(min(index, len(threads) - 1))
            else:
                lb.insert(tk.END, "（还没有历史会话）")
            self._thread_choices = threads
            logging.info("已删除会话 %s", thread.id)

        lb.bind('<Double-Button-1>', _open)
        btns = ttk.Frame(win)
        btns.pack(pady=8)
        ttk.Button(btns, text="打开", command=_open).pack(side=tk.LEFT, padx=4)
        ttk.Button(btns, text="删除选中", command=_delete).pack(side=tk.LEFT, padx=4)
        ttk.Button(btns, text="关闭", command=win.destroy).pack(side=tk.LEFT, padx=4)

    def _show_results_dialog(self):
        """管理已保存的完整查询结果：查看 SQL、删除单条、清理过期。"""
        store = get_result_store()
        win = tk.Toplevel(self.root)
        win.title("查询结果管理")
        win.geometry("780x420")

        tk.Label(
            win,
            text="这些是 execute_sql 落盘的完整结果。删除后，模型再读取该 result_id 会提示不存在。",
            font=('Microsoft YaHei', 9),
            fg='#3E4C59',
            wraplength=740,
            justify='left',
        ).pack(anchor='w', padx=10, pady=(10, 4))

        frame = ttk.Frame(win)
        frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=4)
        lb = tk.Listbox(frame, font=('Consolas', 9))
        sb = ttk.Scrollbar(frame, orient='vertical', command=lb.yview)
        lb.config(yscrollcommand=sb.set)
        lb.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        sb.pack(side=tk.RIGHT, fill=tk.Y)

        files = []

        def _fmt_size(size):
            if size >= 1024 * 1024:
                return f"{size / (1024 * 1024):.1f} MB"
            if size >= 1024:
                return f"{size / 1024:.1f} KB"
            return f"{size} B"

        def _reload():
            nonlocal files
            files = store.list_files()
            lb.delete(0, tk.END)
            for item in files:
                stamp = time.strftime('%m-%d %H:%M', time.localtime(item["modified_at"]))
                lb.insert(
                    tk.END,
                    f"{stamp}  {item['result_id']}  {_fmt_size(item['size'])}",
                )
            if not files:
                lb.insert(tk.END, "（还没有保存的查询结果）")

        def _selected():
            selection = lb.curselection()
            if not selection or not files:
                return None
            return files[selection[0]]

        def _view(event=None):
            item = _selected()
            if item is None:
                return
            try:
                data = store.load(item["result_id"])
            except Exception as exc:  # noqa: BLE001
                messagebox.showerror("结果详情", str(exc))
                _reload()
                return

            view = tk.Toplevel(win)
            view.title(f"结果详情 - {item['result_id']}")
            view.geometry("720x380")
            box = tk.Text(view, wrap=tk.WORD, font=('Consolas', 10))
            box.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)
            created = data.get("created_at")
            created_text = (
                time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(created))
                if created else "未知"
            )
            columns = ", ".join(str(c) for c in (data.get("columns") or []))
            text = (
                f"result_id: {data.get('result_id', item['result_id'])}\n"
                f"created_at: {created_text}\n"
                f"row_count: {data.get('row_count', len(data.get('rows') or []))}\n"
                f"columns: {columns or '(无)'}\n\n"
                f"SQL:\n{data.get('sql') or '(未记录)'}\n"
            )
            box.insert('1.0', text)
            box.config(state='disabled')

        def _delete():
            item = _selected()
            if item is None:
                return
            if not messagebox.askyesno(
                "删除结果",
                f"确定删除结果 {item['result_id']} 吗？\n删除后无法恢复。",
            ):
                return
            try:
                ok = store.delete(item["result_id"])
            except Exception as exc:  # noqa: BLE001
                messagebox.showerror("结果管理", f"删除失败：{exc}")
                return
            if not ok:
                messagebox.showinfo("结果管理", "该结果已经不存在。")
            _reload()

        def _cleanup():
            try:
                store.cleanup()
            except Exception as exc:  # noqa: BLE001
                messagebox.showerror("结果管理", f"清理失败：{exc}")
                return
            _reload()
            messagebox.showinfo("结果管理", "已清理超过保留期的结果。")

        _reload()
        lb.bind('<Double-Button-1>', _view)

        btns = ttk.Frame(win)
        btns.pack(pady=8)
        ttk.Button(btns, text="查看 SQL", command=_view).pack(side=tk.LEFT, padx=4)
        ttk.Button(btns, text="删除选中", command=_delete).pack(side=tk.LEFT, padx=4)
        ttk.Button(btns, text="清理过期", command=_cleanup).pack(side=tk.LEFT, padx=4)
        ttk.Button(btns, text="关闭", command=win.destroy).pack(side=tk.LEFT, padx=4)

    def _reset_db(self):
        if self._processing:
            messagebox.showwarning(
                "查询进行中",
                "当前还有查询在运行，请等待它完成后再重连数据库。",
            )
            return
        # 后台重连（无弹窗）：取数一律按需，不要求任何预先配置。
        def _on_done(mdb):
            if mdb is None:
                self.status_label.config(
                    text="⚠ 重连未成功——不影响提问：SQLite 发路径，网站发网址或关键词")
                return
            old_db = self.db
            self.db = mdb

            # Agent 在创建时就把 tool_map 绑定到了旧 Database，
            # 只替换 self.db 不会生效；必须丢弃旧 Agent。
            # 同时不再恢复旧线程，避免把上一库的会话带回新连接。
            self.agent_instance = None
            self._pending_history = []
            self._resume_thread_id = None

            if old_db is not None and old_db is not mdb:
                try:
                    old_db.close()
                except Exception as exc:  # noqa: BLE001 - 关闭旧连接失败不影响新连接
                    logging.warning("关闭旧数据库连接失败：%s", exc)

            threading.Thread(target=self._reload_linker, daemon=True).start()
            self.clarifier = Clarifier(self.llm)
            self._update_status()
            self._refresh_dynamic_examples()
            db_count = sum(1 for d in self.db.list_databases() if d['connected'])
            logging.info("数据库已重连：%d 个数据库", db_count)

        def _worker():
            mdb = None
            try:
                from src.config import DATABASES as _cfg
                from src.database import MultiDatabase
                mdb = MultiDatabase(list(_cfg) if _cfg else [])
            except Exception as exc:  # noqa: BLE001
                logging.warning("重连失败：%s", exc)
            self._post_ui(lambda: _on_done(mdb))

        threading.Thread(target=_worker, daemon=True).start()

    def _show_connection_dialog(self, callback):
        """Show a database connection dialog (non-blocking, callback-driven).

        ``callback(mdb)`` is called with a :class:`MultiDatabase` on success
        or ``None`` on cancel.  The dialog manages its own lifecycle — no
        ``wait_window()``, no thread blocking.
        """
        result_holder = {"mdb": None}
        finished = {"flag": False}  # guard against double-callback

        dialog = tk.Toplevel(self.root)
        dialog.title("连接 MySQL 数据库")
        dialog.geometry("560x500")
        dialog.resizable(False, False)
        dialog.transient(self.root)
        dialog.focus_set()  # use focus instead of grab to avoid freeze

        dialog.update_idletasks()
        x = self.root.winfo_rootx() + (self.root.winfo_width() - 560) // 2
        y = self.root.winfo_rooty() + (self.root.winfo_height() - 500) // 2
        dialog.geometry(f"+{x}+{y}")

        # Track discovered databases
        discovered = {"dbs": [], "check_vars": {}, "error": None}

        # ---- Header ----
        header = tk.Label(dialog,
                          text="🔗  连接 MySQL 数据库\n"
                               "输入连接信息，自动发现服务器上的所有数据库",
                          font=('Microsoft YaHei', 12, 'bold'),
                          fg='#37474F', pady=10)
        header.pack(fill=tk.X, padx=20)

        # ---- Connection fields ----
        fields_frame = ttk.LabelFrame(dialog, text="连接参数", padding=(12, 8))
        fields_frame.pack(fill=tk.X, padx=20, pady=(4, 8))

        row1 = ttk.Frame(fields_frame)
        row1.pack(fill=tk.X, pady=2)
        ttk.Label(row1, text="主机地址", width=10).pack(side=tk.LEFT)
        host_var = tk.StringVar(value="localhost")
        ttk.Entry(row1, textvariable=host_var, width=20).pack(side=tk.LEFT, padx=(4, 16))

        ttk.Label(row1, text="端口", width=6).pack(side=tk.LEFT)
        port_var = tk.StringVar(value="3306")
        ttk.Entry(row1, textvariable=port_var, width=8).pack(side=tk.LEFT, padx=(4, 0))

        row2 = ttk.Frame(fields_frame)
        row2.pack(fill=tk.X, pady=2)
        ttk.Label(row2, text="用户名", width=10).pack(side=tk.LEFT)
        user_var = tk.StringVar(value="root")
        ttk.Entry(row2, textvariable=user_var, width=20).pack(side=tk.LEFT, padx=(4, 16))

        ttk.Label(row2, text="密码", width=6).pack(side=tk.LEFT)
        pwd_var = tk.StringVar(value="")
        pwd_entry = ttk.Entry(row2, textvariable=pwd_var, width=20, show="●")
        pwd_entry.pack(side=tk.LEFT, padx=(4, 0))

        def _clean_pwd():
            """Strip whitespace + remove invisible unicode garbage from copy-paste."""
            raw = pwd_var.get()
            # Remove all invisible/control characters except normal space
            cleaned = ''.join(c for c in raw if c.isprintable() or c == ' ')
            return cleaned.strip()

        # Show password checkbox
        show_pwd_var = tk.BooleanVar(value=False)

        def _toggle_pwd():
            pwd_entry.config(show="" if show_pwd_var.get() else "●")

        ttk.Checkbutton(row2, text="显示", variable=show_pwd_var,
                        command=_toggle_pwd).pack(side=tk.LEFT, padx=(4, 0))

        # ---- Discover button ----
        discover_frame = ttk.Frame(dialog)
        discover_frame.pack(fill=tk.X, padx=20, pady=(4, 4))

        status_var = tk.StringVar(value="")
        status_label = tk.Label(discover_frame, textvariable=status_var,
                                font=('Microsoft YaHei', 9), fg='#7B8794')

        def _do_discover():
            status_var.set("正在连接服务器并发现数据库……")
            status_label.config(fg='#4A6072')
            discover_btn.config(state='disabled')

            for w in db_list_frame.winfo_children():
                w.destroy()

            def _discover_thread():
                try:
                    dbs = MultiDatabase.discover_databases(
                        host_var.get().strip(),
                        port_var.get().strip(),
                        user_var.get().strip(),
                        _clean_pwd(),
                    )
                    discovered["dbs"] = dbs
                    discovered["error"] = None
                except Exception as e:
                    discovered["dbs"] = []
                    discovered["error"] = str(e)

                dialog.after(0, _show_discovered)

            threading.Thread(target=_discover_thread, daemon=True).start()

        discover_btn = tk.Button(discover_frame, text="🔍 发现数据库",
                                 font=('Microsoft YaHei', 10),
                                 bg='#4A6B8A', fg='white', padx=16, pady=4,
                                 relief='flat', cursor='hand2',
                                 command=_do_discover)
        discover_btn.pack(side=tk.LEFT)
        status_label.pack(side=tk.LEFT, padx=(10, 0))

        # ---- Database list (scrollable) ----
        db_list_container = ttk.LabelFrame(dialog, text="发现的数据库（勾选要连接的）",
                                            padding=(8, 4))
        db_list_container.pack(fill=tk.BOTH, expand=True, padx=20, pady=(4, 4))

        canvas = tk.Canvas(db_list_container, height=140, highlightthickness=0)
        scrollbar = ttk.Scrollbar(db_list_container, orient='vertical',
                                  command=canvas.yview)
        db_list_frame = ttk.Frame(canvas)
        db_list_frame.bind('<Configure>',
                           lambda e: canvas.configure(scrollregion=canvas.bbox('all')))
        canvas.create_window((0, 0), window=db_list_frame, anchor='nw')
        canvas.configure(yscrollcommand=scrollbar.set)
        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        # Select all / deselect all buttons
        sel_frame = ttk.Frame(db_list_container)
        sel_frame.pack(fill=tk.X, pady=(2, 0))

        def _select_all():
            for var in discovered["check_vars"].values():
                var.set(True)

        def _deselect_all():
            for var in discovered["check_vars"].values():
                var.set(False)

        ttk.Button(sel_frame, text="全选", command=_select_all).pack(side=tk.LEFT, padx=2)
        ttk.Button(sel_frame, text="取消全选", command=_deselect_all).pack(side=tk.LEFT, padx=2)

        hint = tk.Label(sel_frame, text="（至少选择一个数据库）",
                        font=('Microsoft YaHei', 8), fg='#9AA5B1')
        hint.pack(side=tk.RIGHT)

        def _show_discovered():
            discover_btn.config(state='normal')
            for w in db_list_frame.winfo_children():
                w.destroy()
            discovered["check_vars"].clear()

            if discovered["error"]:
                status_var.set(f"连接失败: {discovered['error']}")
                status_label.config(fg='#C62828')
                tk.Label(db_list_frame,
                         text=f"连接失败：{discovered['error']}\n请检查连接参数后重试。",
                         font=('Microsoft YaHei', 10),
                         fg='#C62828', wraplength=450).pack(padx=10, pady=10)
                return

            dbs = discovered["dbs"]
            if not dbs:
                status_var.set("未发现用户数据库")
                status_label.config(fg='#45607A')
                tk.Label(db_list_frame,
                         text="该服务器上没有发现用户数据库。\n请检查权限或尝试其他服务器。",
                         font=('Microsoft YaHei', 10),
                         fg='#7B8794', wraplength=450).pack(padx=10, pady=10)
                return

            status_var.set(f"发现 {len(dbs)} 个数据库")
            status_label.config(fg='#33607F')

            for db_name in dbs:
                var = tk.BooleanVar(value=True)
                discovered["check_vars"][db_name] = var
                cb = ttk.Checkbutton(db_list_frame, text=f"  {db_name}",
                                     variable=var)
                cb.pack(anchor='w', padx=15, pady=1)

        # ---- Bottom buttons ----
        btn_frame = ttk.Frame(dialog, padding=(20, 10))
        btn_frame.pack(fill=tk.X, side=tk.BOTTOM)

        connecting = {"in_progress": False}  # prevent double-click

        def _confirm():
            selected = [db for db, var in discovered["check_vars"].items()
                        if var.get()]
            if not selected:
                messagebox.showwarning("提示",
                                       "请至少选择一个数据库，或点击'发现数据库'后重试。",
                                       parent=dialog)
                return
            if connecting["in_progress"]:
                return
            connecting["in_progress"] = True
            confirm_btn.config(state='disabled')
            status_var.set("正在连接选中的数据库……")
            status_label.config(fg='#4A6072')

            def _connect_thread():
                try:
                    mdb = MultiDatabase.from_server(
                        host=host_var.get().strip(),
                        port=port_var.get().strip(),
                        user=user_var.get().strip(),
                        password=_clean_pwd(),
                        databases=selected,
                    )
                    result_holder["mdb"] = mdb
                    dialog.after(0, _on_connected)
                except Exception as e:
                    dialog.after(0, lambda: _on_connect_error(str(e)))

            threading.Thread(target=_connect_thread, daemon=True).start()

        def _on_connected():
            if finished["flag"]:
                return
            finished["flag"] = True
            mdb = result_holder["mdb"]
            connected = sum(1 for d in mdb.list_databases() if d['connected'])
            failed = len([db for db, var in discovered["check_vars"].items()
                          if var.get()]) - connected
            status_var.set(f"已连接 {connected} 个数据库"
                           + (f"，{failed} 个失败" if failed else ""))
            status_label.config(fg='#33607F')
            # Brief pause so user sees status, then close and call back
            dialog.after(400, lambda: (_close(mdb),))

        def _on_connect_error(err):
            connecting["in_progress"] = False
            confirm_btn.config(state='normal')
            status_var.set(f"连接失败: {err}")
            status_label.config(fg='#C62828')

        def _close(mdb_or_none):
            """Destroy dialog and invoke the outer callback exactly once."""
            try:
                dialog.destroy()
            except Exception:
                pass
            callback(mdb_or_none)

        def _cancel():
            if finished["flag"]:
                return
            finished["flag"] = True
            _close(None)

        confirm_btn = tk.Button(btn_frame, text="✅ 确认连接",
                                font=('Microsoft YaHei', 11, 'bold'),
                                bg='#33607F', fg='white', padx=20, pady=6,
                                relief='flat', cursor='hand2',
                                command=_confirm)
        confirm_btn.pack(side=tk.RIGHT, padx=6)

        tk.Button(btn_frame, text="取消（离线模式）", command=_cancel,
                  bg='#6C757D', fg='white', padx=12, pady=6,
                  font=('Microsoft YaHei', 10),
                  relief='flat', cursor='hand2').pack(side=tk.RIGHT, padx=6)

        dialog.protocol("WM_DELETE_WINDOW", _cancel)
        # Done — dialog lives on its own, callback handles the result

    def _reload_linker(self):
        try:
            self.linker = SchemaLinker(self.db)
        except Exception:
            pass

    # ==================================================================
    # Send message & process
    # ==================================================================

    # ------------------------------------------------------------------
    # Query lifecycle
    # ------------------------------------------------------------------

    def _set_input_enabled(self, enabled: bool) -> None:
        """处理期间锁住输入区，避免同一 Agent 被并发调用。"""
        try:
            self.input_text.config(state='normal' if enabled else 'disabled')
            self.send_btn.config(
                state='normal' if enabled else 'disabled',
                text='发送' if enabled else '思考中...',
            )
        except tk.TclError:
            pass

    def _is_query_active(self, query_id: int) -> bool:
        """当前界面是否仍在等待这个 query_id 的结果。"""
        return (
            not self._closing
            and self._processing
            and query_id == self._active_query_id
        )

    def _post_ui(self, fn) -> None:
        """从后台线程安全地投递 UI 更新；窗口已关闭时静默忽略。

        after() 不可用（无主循环的测试环境/解释器收尾期）时退化为同步执行，
        回调内部再碰控件失败也只吞不炸。"""
        if self._closing:
            return
        try:
            self.root.after(0, fn)
        except (tk.TclError, RuntimeError):
            try:
                fn()
            except (tk.TclError, RuntimeError):
                pass

    def _finish_query(self, query_id: int) -> None:
        """结束本轮查询并恢复输入。只允许当前 query 调用。"""
        if query_id != self._active_query_id:
            return
        self._processing = False
        self._set_input_enabled(True)
        try:
            self.input_text.focus_set()
        except tk.TclError:
            pass

    def _make_thinking_callback(self, block, query_id: int):
        """把事件绑定到发起它的 QueryBlock，而不是全局 active_block。"""

        def _callback(icon, title, detail="", status="info"):
            if not self._is_query_active(query_id) or block is None:
                return
            block.add_thinking_step(icon, title, detail, status)

        return _callback

    def _send_message(self):
        if self._processing:
            return

        question = self.input_text.get('1.0', tk.END).strip()
        if not question:
            return

        # 按需取数模式：不再拦截发送——网页搜索/抓取与 SQLite 现场挂载始终可用；
        # 若 db 尚未初始化（极端时序），先补一个空注册表保证 attach 可用。
        if self.db is None:
            try:
                from src.config import DATABASES as _cfg
                from src.database import MultiDatabase
                self.db = MultiDatabase(list(_cfg) if _cfg else [])
            except Exception:  # noqa: BLE001 - 初始化失败由模型在对话中解释
                pass

        self._hide_link_panel()
        # 先占住本轮，再清空输入；防止 Enter 连发导致两个 Agent 并发。
        self._processing = True
        self._active_query_id += 1
        query_id = self._active_query_id

        self.input_text.delete('1.0', tk.END)
        self._set_input_enabled(False)
        self.status_label.config(text='正在分析查询……', fg='#4A6072')

        # Create a new QueryBlock for this question
        block = QueryBlock(self.chat_frame, question, self)
        block.pack(fill=tk.X, padx=2, pady=2)
        self.query_blocks.append(block)
        self.active_block = block

        # 如果勾选了"收起所有思考过程"，自动折叠新查询块的思考过程
        if self.auto_collapse_thinking.get():
            self.root.after(100, block._collapse)

        # Show initial thinking step
        block.add_thinking_step("🚀", "收到查询请求",
                                f"正在开始处理你的问题……")

        # Auto-scroll to the new block
        self.root.after(100, lambda: (self.chat_canvas.yview_moveto(1.0), self.root.update_idletasks()))

        # Process in background
        threading.Thread(
            target=self._process,
            args=(question, question, block, query_id),
            daemon=True,
        ).start()

    # GUI 回收线程的等待上限 = agent 内部预算 + 40s 收尾余量（避免两层同时到点）
    AGENT_TIMEOUT = AGENT_RUNTIME_TIMEOUT + 40

    def _process(self, question, context, block, query_id):
        """Background processing thread with timeout."""
        result_holder = {"result": None, "error": None}
        # 惰性补启 embedding：启动时无数据源被跳过，现在（可能已挂载/有平台源）再试一次
        self._post_ui(self._maybe_start_embedding)

        def _run_agent():
            try:
                agent_question = context if context else question

                # Handle /clear and /reset commands
                if question.strip().lower() in ("/clear", "/reset"):
                    if self.agent_instance:
                        self.agent_instance.conversation_history.clear()
                        new_thread = getattr(self.agent_instance, "new_thread", None)
                        if callable(new_thread):
                            # pydantic 后端的完整消息历史也要丢弃，
                            # 否则下一轮仍会从旧线程恢复。
                            self._resume_thread_id = new_thread()
                        else:
                            # legacy 后端：清掉线程绑定，下一轮会新建线程。
                            self.agent_instance.thread_id = None
                            self._resume_thread_id = None
                    result_holder["result"] = {
                        "success": True,
                        "sql": "",
                        "result": {
                            "message": "对话历史已清空。",
                            "rows": None, "columns": None,
                        },
                        "error": None,
                        "iterations": 0,
                    }
                    return

                # Reuse or create Agent instance
                if self.agent_instance is None:
                    database_name = getattr(self.db, "db_name", None)
                    self.agent_instance = create_agent(
                        self.db, self.llm, self.linker, self.fewshot, self.clarifier,
                        thinking_callback=self._make_thinking_callback(block, query_id),
                        thread_id=self._resume_thread_id,
                        database_name=database_name,
                    )
                    self._resume_thread_id = getattr(
                        self.agent_instance, "thread_id", None
                    )
                    if self._pending_history:
                        self.agent_instance.conversation_history = self._pending_history
                        self._pending_history = []
                agent = self.agent_instance

                def _gui_clarify(prompt, options):
                    # 超时/清空后旧线程不能再弹出澄清框。
                    if not self._is_query_active(query_id):
                        return None
                    answers = self._show_clarification_dialog([{
                        "prompt": prompt, "options": options,
                    }])
                    if not self._is_query_active(query_id):
                        return None
                    return answers[0][1] if answers else None

                result_holder["result"] = agent.run(
                    agent_question,
                    clarification_callback=_gui_clarify,
                    conversation_context=agent.conversation_history)
            except Exception as e:
                result_holder["error"] = str(e)
                logging.error("处理异常: %s", e, exc_info=True)

        thread = threading.Thread(target=_run_agent, daemon=True)
        thread.start()
        thread.join(timeout=self.AGENT_TIMEOUT)

        if thread.is_alive():
            logging.error("Agent timed out after %d seconds", self.AGENT_TIMEOUT)
            # 只把本轮标记为结束；后台线程无法强杀，但它的回调会因
            # _processing=False / query_id 不匹配而被忽略。
            self._post_ui(lambda: self._show_error(
                question,
                f"查询超时（>{self.AGENT_TIMEOUT}秒）：平台页面大而慢——可简化问题、"
                "指定具体数据页/接口链接，或稍后重试（京东类 SPA 站需浏览器渲染支持）。",
                block,
                query_id,
            ))
            return

        if result_holder["error"]:
            self._post_ui(lambda: self._show_error(
                question, result_holder["error"], block, query_id))
            return

        self._post_ui(lambda: self._show_result(
            question, result_holder["result"], block, query_id))

    def _show_result(self, question, result, block, query_id):
        if not self._is_query_active(query_id):
            return

        self._finish_query(query_id)
        self._update_status()

        if block is None:
            return
        try:
            if not block.winfo_exists():
                return
        except tk.TclError:
            return

        if result["success"]:
            sql = result.get("sql", "")
            rows = result.get("result", {}).get("rows")
            columns = result.get("result", {}).get("columns")
            msg = result.get("result", {}).get("message", "")

            # Build result message and show in block
            if rows is not None and columns is not None and len(rows) > 0:
                message = f"查询完成，共 {len(rows)} 条记录"
            elif msg:
                message = msg
            else:
                message = "查询已执行完成。"

            block.add_thinking_step(
                "✅", "查询执行成功",
                message,
                status="done")
            chart_imgs = result.get("result", {}).get("chart_images") or []
            col_trans = result.get("result", {}).get("column_translations") or {}
            # Apply column translations
            if col_trans and columns:
                columns = [col_trans.get(c, c) for c in columns]
            block.show_result(sql, message, rows, columns, success=True,
                              chart_images=chart_imgs)
            self._maybe_offer_link_panel(msg)
        else:
            error = result.get("error", "未知错误")
            block.add_thinking_step(
                "❌", "查询未能完成",
                f"错误信息：{error[:200]}",
                status="error")
            block.show_result("", f"查询失败：{error}", None, None, success=False)
            self._maybe_offer_link_panel(error)

        self.root.after(200, lambda: self.chat_canvas.yview_moveto(1.0))

    def _show_error(self, question, error, block, query_id):
        if not self._is_query_active(query_id):
            return

        self._finish_query(query_id)
        self._update_status()

        if block is not None:
            try:
                if not block.winfo_exists():
                    return
            except tk.TclError:
                return
            block.add_thinking_step(
                "❌", "处理过程出错",
                f"错误信息：{error[:200]}",
                status="error")
            block.show_result("", f"处理异常：{error}", None, None, success=False)
            self._maybe_offer_link_panel(error)

    # ==================================================================
    # Clarification dialog
    # ==================================================================

    def _show_clarification_dialog(self, clarifications):
        """Show clarification dialog with options + free-text input.
        Returns list of (prompt, answer) tuples.
        answer = '__GUESS__' means user wants AI to decide."""
        clarifications = normalize_clarifications(clarifications)
        result_holder = {"answers": []}
        done_event = threading.Event()

        def _create():
            question_count = len(clarifications)
            screen_w = self.root.winfo_screenwidth()
            screen_h = self.root.winfo_screenheight()
            dialog_width = min(780, int(screen_w * 0.65))
            # Height grows with content: header ~60 + each question ~260 + buttons ~60
            dialog_height = min(160 + question_count * 260, int(screen_h * 0.85))
            dialog_height = max(dialog_height, 380)

            dialog = tk.Toplevel(self.root)
            dialog.title("需要澄清 - 请帮我理解你的需求")
            dialog.geometry(f"{dialog_width}x{dialog_height}")
            dialog.minsize(550, 400)
            dialog.resizable(True, True)
            dialog.transient(self.root)
            dialog.grab_set()

            # Center on screen
            dialog.update_idletasks()
            x = max(0, (screen_w - dialog_width) // 2)
            y = max(0, (screen_h - dialog_height) // 2)
            dialog.geometry(f"+{x}+{y}")

            # ---- Top bar: header + scrollable area placeholder ----
            header = tk.Label(dialog,
                              text="⚠️ 你的查询存在多种理解方式\n"
                                   "请选择或直接描述你的真实意图：",
                              font=('Microsoft YaHei', 11, 'bold'),
                              fg='#45607A', pady=8)
            header.pack(fill=tk.X, padx=15)

            selections = []

            # ---- Scrollable content with dynamic width tracking ----
            canvas = tk.Canvas(dialog, highlightthickness=0, bg='#F4F7FA')
            scrollbar = ttk.Scrollbar(dialog, orient='vertical', command=canvas.yview)
            scroll_frame = ttk.Frame(canvas)

            # The inner window — canvas will keep its width == canvas width
            _win_id = canvas.create_window((0, 0), window=scroll_frame,
                                           anchor='nw', tags=('inner',))

            def _on_canvas_resize(event):
                """Keep inner frame width synced with canvas width."""
                canvas.itemconfig(_win_id, width=event.width)
                # Also update wraplengths on all wrappable labels
                _new_wrap = max(100, event.width - 80)
                for lbl in _wrappable_labels:
                    try:
                        lbl.configure(wraplength=_new_wrap)
                    except Exception:
                        pass

            canvas.bind('<Configure>', _on_canvas_resize)

            def _on_frame_configure(event):
                canvas.configure(scrollregion=canvas.bbox('all'))

            scroll_frame.bind('<Configure>', _on_frame_configure)

            canvas.configure(yscrollcommand=scrollbar.set)
            canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(8, 0), pady=(4, 0))
            scrollbar.pack(side=tk.RIGHT, fill=tk.Y, pady=(4, 0))

            # Mouse wheel
            def _on_mousewheel(event):
                canvas.yview_scroll(int(-1 * (event.delta / 120)), 'units')
            canvas.bind('<Enter>', lambda e: canvas.bind_all('<MouseWheel>', _on_mousewheel))
            canvas.bind('<Leave>', lambda e: canvas.unbind_all('<MouseWheel>'))

            _wrappable_labels = []  # track labels that need dynamic wraplength

            # ---- Build cards ----
            _initial_wrap = dialog_width - 80

            for i, cl in enumerate(clarifications):
                frame = ttk.LabelFrame(scroll_frame,
                                       text=f" 问题 {i + 1} ",
                                       padding=(10, 10))
                frame.pack(fill=tk.X, padx=8, pady=(8, 4))

                # Question text
                q_label = tk.Label(frame, text=cl['prompt'],
                                   font=('Microsoft YaHei', 10, 'bold'),
                                   fg='#2D3436',
                                   wraplength=_initial_wrap,
                                   justify='left', anchor='w')
                q_label.pack(fill=tk.X, anchor='w', pady=(0, 10))
                _wrappable_labels.append(q_label)

                var = tk.StringVar(value="__GUESS__")

                # Options in a dedicated frame so they stay left-aligned
                opts_frame = ttk.Frame(frame)
                opts_frame.pack(fill=tk.X, anchor='w')

                ttk.Label(opts_frame, text="📌 推荐选项：",
                          font=('Microsoft YaHei', 9, 'bold'),
                          foreground='#5A6B7A').pack(anchor='w', pady=(0, 4))

                for opt in cl["options"]:
                    rb = tk.Radiobutton(opts_frame, text=opt, variable=var,
                                        value=opt,
                                        font=('Microsoft YaHei', 10),
                                        anchor='w', justify='left',
                                        wraplength=_initial_wrap,
                                        padx=20, pady=3)
                    rb.pack(anchor=tk.W)
                    _wrappable_labels.append(rb)

                tk.Radiobutton(opts_frame, text="🤷 让AI根据上下文自行判断",
                               variable=var, value="__GUESS__",
                               font=('Microsoft YaHei', 9),
                               anchor='w', justify='left',
                               wraplength=_initial_wrap,
                               padx=20, pady=3).pack(anchor=tk.W)

                # Custom input
                ttk.Label(frame, text="✏️ 或者自己描述（会覆盖上面的选择）：",
                          font=('Microsoft YaHei', 9),
                          foreground='#1976D2').pack(anchor='w', pady=(10, 4))

                custom_text = tk.Text(frame, height=2, font=('Microsoft YaHei', 10),
                                      relief='solid', bd=1, padx=8, pady=6,
                                      wrap=tk.WORD)
                custom_text.pack(fill=tk.X)
                custom_text.insert('1.0', '')

                selections.append({
                    "prompt": cl["prompt"],
                    "var": var,
                    "text_widget": custom_text,
                })

            # ---- Buttons at dialog bottom (fixed, not scrolled) ----
            # Build them FIRST so they pack before the canvas fills remaining space

            def _confirm():
                answers = []
                for sel in selections:
                    custom = sel["text_widget"].get('1.0', tk.END).strip()
                    if custom:
                        answers.append((sel["prompt"], custom))
                    elif sel["var"].get() and sel["var"].get() != "__GUESS__":
                        answers.append((sel["prompt"], sel["var"].get()))
                result_holder["answers"] = answers
                dialog.destroy()
                done_event.set()

            def _cancel():
                result_holder["answers"] = [
                    (cl["prompt"], "__GUESS__") for cl in clarifications
                ]
                dialog.destroy()
                done_event.set()

            btn_frame = ttk.Frame(dialog, padding=(10, 8))
            btn_frame.pack(fill=tk.X, side=tk.BOTTOM)

            btn_inner = ttk.Frame(btn_frame)
            btn_inner.pack()

            tk.Button(btn_inner, text="✅ 确认", command=_confirm,
                      bg='#33607F', fg='white', padx=20, pady=6,
                      font=('Microsoft YaHei', 11, 'bold'),
                      relief='flat', cursor='hand2').pack(side=tk.RIGHT, padx=8)
            tk.Button(btn_inner, text="全部交由AI判断", command=_cancel,
                      bg='#6C757D', fg='white', padx=14, pady=6,
                      font=('Microsoft YaHei', 10),
                      relief='flat', cursor='hand2').pack(side=tk.RIGHT, padx=8)

            dialog.protocol("WM_DELETE_WINDOW", _cancel)

        self.root.after(0, _create)
        done_event.wait()
        return result_holder["answers"]

    # ==================================================================
    # Export
    # ==================================================================

    def append_stream_text(self, text):
        self._stream_buffer.append(text)
        # Update the stream_text StringVar
        current = self.stream_text.get()
        self.stream_text.set(current + text)

    def finish_stream(self):
        self._stream_buffer.clear()

    def _export_csv(self):
        # Find last block with data
        for block in reversed(self.query_blocks):
            if hasattr(block, 'tree') and hasattr(block, '_last_rows') and hasattr(block, '_last_columns'):
                rows = block._last_rows
                columns = block._last_columns
                file_path = filedialog.asksaveasfilename(
                    defaultextension=".csv",
                    filetypes=[("CSV 文件", "*.csv"), ("所有文件", "*.*")]
                )
                if not file_path:
                    return
                try:
                    with open(file_path, 'w', newline='', encoding='utf-8-sig') as f:
                        import csv as _csv
                        w = _csv.writer(f)
                        w.writerow(list(columns))
                        for row in rows:
                            w.writerow(row)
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
        if self._processing:
            if not messagebox.askyesno(
                "查询进行中",
                "当前查询还没有完成，确定要退出吗？",
            ):
                return
        self._closing = True
        self.save_history()
        self.root.destroy()


# ==================================================================
# Entry
# ==================================================================

def gui():
    """启动图形界面。

    供根目录入口 ``run.py`` 以及 ``python -m src.gui`` 调用。
    """
    root = tk.Tk()
    app = Text2SQLGUI(root)
    root.mainloop()


if __name__ == "__main__":
    gui()
