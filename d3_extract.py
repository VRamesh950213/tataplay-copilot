"""Part D task 3: validated extraction with retry and graceful failure."""
import json
from typing import Literal, Optional
import mock_llm
import pandas as pd
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field, ValidationError
from llm_client import call_llm, reset_stats, stats, to_messages
from report import Report

R = Report("partD3")


class TicketRecord(BaseModel):
    """Structured fields extracted from one support ticket."""
    subscriber_id: Optional[str] = None
    category: Literal["billing", "signal", "plan_change", "cancellation", "other"]
    urgency: int = Field(ge=1, le=5)
    wants_refund: bool


R.h("What Pydantic does")
demo = []
for label, kw in [("urgency='3' (string)", dict(category="billing", urgency="3", wants_refund=False)),
                  ("urgency=9", dict(category="billing", urgency=9, wants_refund=False)),
                  ("category='refund'", dict(category="refund", urgency=3, wants_refund=False))]:
    try:
        rec = TicketRecord(**kw)
        demo.append([label, "accepted", f"urgency converted to {rec.urgency!r} ({type(rec.urgency).__name__})"])
    except ValidationError as e:
        er = e.errors()[0]
        demo.append([label, "ValidationError", f"field={er['loc'][0]}, type={er['type']}"])
R.table(pd.DataFrame(demo, columns=["input", "result", "detail"]))

parser = PydanticOutputParser(pydantic_object=TicketRecord)
prompt = ChatPromptTemplate.from_messages([
    ("system", "TICKET EXTRACTOR. Extract the fields of the customer support ticket. Reply with one JSON object only.\n{format_instructions}"),
    ("human", "{ticket}"),
]).partial(format_instructions=parser.get_format_instructions())
hold = {}


def llm_step(pv):
    """Call the model and remember the messages and reply so a failed parse can be retried with feedback."""
    msgs = to_messages(pv)
    hold["msgs"], hold["reply"] = msgs, call_llm(msgs)
    return hold["reply"]


chain = prompt | llm_step | parser


def failure_kind(text):
    """Classify a bad first reply."""
    try:
        d = json.loads(text)
    except Exception:
        return "not valid JSON: chatty prose" if text.startswith("Sure!") else "not valid JSON: unreadable ticket"
    return "valid JSON, urgency out of range" if isinstance(d.get("urgency"), int) and d["urgency"] > 5 else "valid JSON, category outside list"


tk = pd.read_csv("data/raw/tickets.csv")
mock_llm.reset()
reset_stats()
out, kinds = [], []
for _, row in tk.iterrows():
    attempts, rec = 1, None
    try:
        rec = chain.invoke({"ticket": row["text"]})
    except OutputParserException as e:
        kinds.append(failure_kind(hold["reply"]))
        msgs, bad, err = list(hold["msgs"]), hold["reply"], e
        for _ in range(2):
            msgs = msgs + [{"role": "assistant", "content": bad}, {"role": "user", "content": f"VALIDATION ERROR: {err}"}]
            attempts += 1
            bad = call_llm(msgs)
            try:
                rec = parser.parse(bad)
                break
            except OutputParserException as e2:
                err = e2
    status = "manual_review" if rec is None else ("valid" if attempts == 1 else "valid_after_retry")
    out.append({"ticket_id": row["ticket_id"], "status": status, "attempts": attempts,
                "record": json.loads(rec.model_dump_json()) if rec else None})
with open("outputs/ticket_extractions.jsonl", "w", encoding="utf-8") as f:
    for o in out:
        f.write(json.dumps(o) + "\n")
st = pd.Series([o["status"] for o in out]).value_counts()
recs = [o["record"] for o in out if o["record"]]
R.h("Extraction run (150 tickets, file order)")
R.kv({"valid on first attempt": int(st.get("valid", 0)), "valid after retry": int(st.get("valid_after_retry", 0)),
      "manual_review": int(st.get("manual_review", 0)), "first-attempt failures": len(kinds),
      "rate-limited responses recovered": stats["rate_limited"],
      "valid records with wants_refund true": sum(r["wants_refund"] for r in recs),
      "valid records with null subscriber_id": sum(r["subscriber_id"] is None for r in recs)})
R.p("First-attempt failure kinds:")
R.table(pd.Series(kinds).value_counts().rename_axis("kind").reset_index(name="count"))
R.p("In production a `manual_review` ticket would not crash or block the queue: it goes to a human review queue (with the raw text, the model's last reply and the validation errors), "
    "the subscriber receives a normal acknowledgement, and the case is counted so recurring failure types can be used to improve the prompt or schema.")
R.save()
print("D3 done", dict(st))