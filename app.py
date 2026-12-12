import gradio as gr
import json
from src.agent import PizzeriaAssistant


def _ticket_json(ticket):
    """Serialize the current OrderTicket basket to display JSON (dict for gr.JSON)."""
    if hasattr(ticket, "model_dump"):
        return ticket.model_dump()
    if isinstance(ticket, dict):
        return ticket
    return {"restaurant_name": getattr(ticket, "restaurant_name", ""), "items": [], "total_da": 0}


def _calc_total(ticket):
    """Calculate total from basket line items in DA."""
    if isinstance(ticket, dict):
        total = ticket.get("total_da", 0)
        return f"{float(total):,.2f} DA"
    total = getattr(ticket, "total_da", None)
    if total:
        return f"{float(total):,.2f} DA"
    total = 0.0
    items = getattr(ticket, "items", getattr(ticket, "basket", None))
    if items:
        for it in items:
            if isinstance(it, dict):
                price = float(it.get("unit_price_da", it.get("price", 0)))
                qty = int(it.get("quantity", 1))
            else:
                price = float(getattr(it, "unit_price_da", getattr(it, "price", 0)))
                qty = int(getattr(it, "quantity", 1))
            total += price * qty
    return f"{total:,.2f} DA"


def reply(message, history, mode, state):
    if state is None:
        state = PizzeriaAssistant(mode=mode)
    assistant = state
    answer, ticket = assistant.chat(message)
    new_history = history + [
        {"role": "user", "content": message},
        {"role": "assistant", "content": f"{answer}\n\n**Total: {_calc_total(ticket)}**"},
    ]
    yield new_history, state, _ticket_json(ticket), _calc_total(ticket)


def reset(state):
    return [], None, "{}", "0.00 DA"


with gr.Blocks() as demo:
    gr.Markdown("# 🍕 Pizzeria Assistant")

    state = gr.State(None)

    with gr.Row():
        with gr.Column(scale=2):
            mode = gr.Radio(["rag", "full_prompt"], value="rag", label="Mode")
            chat = gr.Chatbot(label="Chat")
            msg = gr.Textbox(placeholder="Type your order…", show_label=False)

            with gr.Row():
                send = gr.Button("Send", variant="primary")
                reset_btn = gr.Button("Reset Session", variant="secondary")

        with gr.Column(scale=1):
            json_panel = gr.JSON(label="OrderTicket Basket", value={})
            total_box = gr.Textbox(label="Total (DA)", value="0.00 DA", interactive=False)

    def on_send(message, history, mode, state):
        yield from reply(message, history, mode, state)

    msg.submit(on_send, [msg, chat, mode, state], [chat, state, json_panel, total_box])
    send.click(on_send, [msg, chat, mode, state], [chat, state, json_panel, total_box])
    reset_btn.click(reset, outputs=[chat, state, json_panel, total_box])


if __name__ == "__main__":
    demo.launch()
