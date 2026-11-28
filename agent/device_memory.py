"""Explicit user-owned device facts. SQLite never uses model-supplied identity."""
import re
import sqlite3
from contextlib import closing
from datetime import datetime, timezone

FIELDS = ("型号", "面积", "地面")
HELP = ("设备指令：/记住 客厅 型号 A1、/更正 客厅 型号 A2、/查看 [设备]、"
        "/忘记 客厅 [字段]、/咨询 客厅 问题、/历史。字段可选型号、面积、地面。")
VALID_ALIAS = re.compile(r"[\w-]{1,32}")
MODEL_QUESTION = re.compile(r"(?:什么型号|型号是?(?:什么|多少)|型号)[呢吗]?[？?。]?$")
NATURAL_WRITE = re.compile(r"(?:请)?(记住|更正)\s*([\w-]{1,32}?)的(型号|面积|地面)(?:是|为|改为|更正为)(.{1,80}?)[。！]?$")


class DeviceMemory:
    def __init__(self, path):
        self.path = path
        with closing(sqlite3.connect(path)) as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS facts (
                    owner TEXT, alias TEXT, field TEXT, value TEXT NOT NULL,
                    source_thread TEXT NOT NULL, source_text TEXT NOT NULL, updated_at TEXT NOT NULL,
                    PRIMARY KEY(owner,alias,field));
                CREATE TABLE IF NOT EXISTS pending (
                    owner TEXT, thread TEXT, question TEXT NOT NULL, PRIMARY KEY(owner,thread));
            """)

    def route(self, owner, thread, text, trace):
        """Return (direct reply, question for the model). Keep one transaction per decision."""
        with closing(sqlite3.connect(self.path, timeout=15)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            aliases = [r[0] for r in db.execute(
                "SELECT DISTINCT alias FROM facts WHERE owner=? ORDER BY alias", (owner,))]
            words = text.split(maxsplit=3)
            natural = NATURAL_WRITE.fullmatch(text)
            if natural:
                action, alias, field, value = natural.groups()
                words = ["/" + action, alias, field, value]
            action = words[0] if words else ""
            if action in ("/记住", "/更正"):
                trace["operation"] = "write"
                if len(words) != 4 or not VALID_ALIAS.fullmatch(words[1]) or words[2] not in FIELDS:
                    return HELP, text
                _, alias, field, value = words
                if len(value) > 80 or "\n" in value:
                    return "请提供不超过 80 个字的单行字段值。", text
                if action == "/更正" and not db.execute(
                    "SELECT 1 FROM facts WHERE owner=? AND alias=? AND field=?", (owner, alias, field)
                ).fetchone():
                    return "尚未记录该字段，请先用 /记住 添加。", text
                db.execute("""INSERT INTO facts VALUES (?,?,?,?,?,?,?)
                    ON CONFLICT(owner,alias,field) DO UPDATE SET value=excluded.value,
                    source_thread=excluded.source_thread,source_text=excluded.source_text,
                    updated_at=excluded.updated_at""",
                    (owner, alias, field, value, thread, text, datetime.now(timezone.utc).isoformat()))
                trace["written"] = {alias: {field: value}}
                return f"已保存{alias}的{field}为{value}。", text
            if action == "/忘记":
                trace["operation"] = "delete"
                if len(words) not in (2, 3) or (len(words) == 3 and words[2] not in FIELDS):
                    return HELP, text
                sql, args = "DELETE FROM facts WHERE owner=? AND alias=?", (owner, words[1])
                if len(words) == 3:
                    sql += " AND field=?"
                    args += (words[2],)
                n = db.execute(sql, args).rowcount
                if n:
                    trace["written"] = {words[1]: {words[2]: None} if len(words) == 3 else None}
                return (f"已删除 {n} 条设备信息。" if n else "没有找到该设备信息。"), text

            question = text
            selected = None
            if action == "/查看":
                if len(words) > 2:
                    return HELP, text
                selected = words[1] if len(words) == 2 else None
            elif action == "/咨询":
                parts = text.split(maxsplit=2)
                if len(parts) != 3:
                    return HELP, text
                _, selected, question = parts
            elif action.startswith("/"):
                return HELP, text
            else:
                pending = db.execute("SELECT question FROM pending WHERE owner=? AND thread=?",
                                     (owner, thread)).fetchone()
                db.execute("DELETE FROM pending WHERE owner=? AND thread=?", (owner, thread))
                if pending and text in aliases:
                    selected, question = text, pending[0]
                else:
                    matches = [alias for alias in aliases if (
                        re.search(r"(?<![A-Za-z0-9])" + re.escape(alias) + r"(?![A-Za-z0-9])", text)
                        if alias.isascii() else alias in text
                    )]
                    refers = any(w in text for w in ("这台", "那台", "我的设备", "我的机器", "我家的机器"))
                    if len(matches) == 1:
                        selected = matches[0]
                    elif matches or refers:
                        choices = matches or aliases
                        if len(choices) > 1:
                            db.execute("INSERT OR REPLACE INTO pending VALUES(?,?,?)", (owner, thread, text))
                            trace["operation"] = "clarify"
                            return "请确认是哪台设备：" + "、".join(choices), text
                        if not choices:
                            if MODEL_QUESTION.search(text):
                                trace["operation"] = "clarify"
                                return "还没有设备画像，请告诉我设备的型号或别名。", text
                            return None, text
                        selected = choices[0]
                    elif MODEL_QUESTION.search(text) and re.search(r"(?:的|是)什么型号", text):
                        trace["operation"] = "read"
                        return "没有找到对应的设备画像，请确认设备别名。", text
                    else:
                        return None, text

            sql, args = "SELECT alias,field,value FROM facts WHERE owner=?", (owner,)
            if selected is not None:
                sql += " AND alias=?"
                args += (selected,)
            facts = {}
            for alias, field, value in db.execute(sql + " ORDER BY alias,field", args):
                facts.setdefault(alias, {})[field] = value
            trace.update(operation="read", read=facts)
            if not facts:
                return "尚未记录该设备的信息。", question
            if action == "/查看":
                return "\n".join(a + "：" + "，".join(k + " " + v for k, v in row.items())
                                 for a, row in facts.items()), question
            if MODEL_QUESTION.search(question):
                value = facts[selected].get("型号")
                return (f"{selected}的型号是{value}。" if value else "尚未记录该设备的型号。"), question
            return None, question
