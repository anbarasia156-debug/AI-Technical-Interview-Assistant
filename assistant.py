import argparse
import json
import re
from datetime import datetime
from pathlib import Path

import nltk
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer


def ensure_nltk() -> None:
    for path, pkg in [
        ("tokenizers/punkt", "punkt"),
        ("corpora/stopwords", "stopwords"),
        ("corpora/wordnet", "wordnet"),
    ]:
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(pkg, quiet=True)


class TechnicalInterviewAssistant:
    def __init__(self, bank_path: Path) -> None:
        ensure_nltk()
        with bank_path.open("r", encoding="utf-8") as f:
            data = json.load(f)

        self.coding_problems: list[dict] = data["coding_problems"]
        self.system_design: list[dict] = data["system_design"]
        self.tech_concepts: list[dict] = data["tech_concepts"]
        self.lemmatizer = WordNetLemmatizer()
        try:
            self.stop_words = set(stopwords.words("english"))
        except LookupError:
            self.stop_words = {"the", "and", "of", "to", "in", "for", "a"}

        self.practice_history: list[dict] = []

    def list_problems(self, difficulty: str | None = None) -> pd.DataFrame:
        rows = self.coding_problems
        if difficulty:
            rows = [p for p in rows if p["difficulty"].lower() == difficulty.lower()]
        return pd.DataFrame(
            [{"id": p["id"], "topic": p["topic"], "difficulty": p["difficulty"], "title": p["title"]} for p in rows]
        )

    def evaluate_code(self, problem_id: str, code_text: str) -> dict:
        problem = next((p for p in self.coding_problems if p["id"] == problem_id), None)
        if not problem:
            raise ValueError(f"Unknown problem_id: {problem_id}")

        tokens = set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", code_text.lower()))
        expected = problem["expected_keywords"]
        matched = [kw for kw in expected if kw.lower() in tokens]
        keyword_score = (len(matched) / max(len(expected), 1)) * 60

        has_def = 20 if "def " in code_text else 0
        has_return = 20 if "return " in code_text else 0
        total_score = round(min(100.0, keyword_score + has_def + has_return), 1)

        feedback = []
        if not has_def:
            feedback.append("Wrap logic inside a function (`def ...`).")
        if not has_return:
            feedback.append("Include a `return` statement.")
        missing = [kw for kw in expected if kw not in matched]
        if missing:
            feedback.append(f"Consider using concepts/keywords: {', '.join(missing)}.")
        if not feedback:
            feedback.append("Good structure and expected algorithmic keywords detected.")

        result = {
            "problem_id": problem_id,
            "title": problem["title"],
            "score": total_score,
            "matched_keywords": matched,
            "expected_complexity": f"Time {problem['time_complexity']}, Space {problem['space_complexity']}",
            "feedback": feedback,
        }
        self.practice_history.append(result)
        return result

    def build_session_report(self, student_code: str = "DAS016396") -> str:
        df = self.list_problems()
        lines = [
            "# AI Technical Interview Assistant — Session Report",
            "",
            f"- **Task ID:** AI-RP-007",
            f"- **Student Code:** {student_code}",
            f"- **Generated At:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            "",
            "## Coding Problem Bank Summary",
            "",
            df.to_markdown(index=False),
            "",
            "## System Design Prompts",
            "",
        ]
        for sd in self.system_design:
            lines.append(f"- **{sd['title']}:** {', '.join(sd['key_components'])}")

        lines.extend(["", "## Technical Concept Prompts", ""])
        for tc in self.tech_concepts:
            lines.append(f"- **{tc['topic']}:** {tc['question']} *(Key: {', '.join(tc['key_points'])})*")

        lines.extend(["", "## Practice Evaluations", ""])
        if not self.practice_history:
            lines.append("- No code submissions evaluated yet.")
        else:
            for item in self.practice_history:
                lines.append(
                    f"- **{item['problem_id']} ({item['title']}):** {item['score']}/100 — "
                    f"{item['expected_complexity']} | {'; '.join(item['feedback'])}"
                )

        return "\n".join(lines).strip() + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="AI Technical Interview Assistant (AI-RP-007)")
    parser.add_argument("--bank", type=Path, default=Path("question_bank.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("reports"))
    parser.add_argument("--difficulty", type=str, default=None)
    parser.add_argument("--sample-code", type=Path, default=None)
    args = parser.parse_args()

    assistant = TechnicalInterviewAssistant(args.bank)
    print(assistant.list_problems(args.difficulty).to_string(index=False))

    if args.sample_code and args.sample_code.exists():
        code_text = args.sample_code.read_text(encoding="utf-8")
        ev = assistant.evaluate_code("CP-01", code_text)
        print(f"\nEvaluation ({ev['problem_id']}): {ev['score']}/100")
        for f in ev["feedback"]:
            print(f" - {f}")
    else:
        demo_code = "def two_sum(nums, target):\n    seen = {}\n    for i, n in enumerate(nums):\n        if target - n in seen:\n            return [seen[target - n], i]\n        seen[n] = i"
        ev = assistant.evaluate_code("CP-01", demo_code)
        print(f"\nDemo Evaluation ({ev['problem_id']}): {ev['score']}/100")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.out_dir / "interview_session_report.md"
    report_path.write_text(assistant.build_session_report(), encoding="utf-8")
    print(f"\nSaved report: {report_path}")


if __name__ == "__main__":
    main()