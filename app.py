import gradio as gr
import 【entity-torch¦canonical_name=torch】
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    import spaces
    gpu = spaces.GPU
except ImportError:
    def gpu(fn):
        return fn

MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"
DEVICE = "cuda" if 【entity-torch¦canonical_name=torch】.cuda.is_available() else "cpu"
DTYPE = 【entity-torch¦canonical_name=torch】.float16 if DEVICE == "cuda" else 【entity-torch¦canonical_name=torch】.float32

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    torch_dtype=DTYPE,
).to(DEVICE)
model.eval()

SYSTEM_PROMPT = """
أنت QAL-0، مساعد ذكاء اصطناعي متخصص في الفيزياء والرياضيات والبرمجة.
حل المسألة بالعربية البسيطة والدقيقة، واستخدم المصطلحات الإنجليزية عند الحاجة.
لا تخترع أي معطيات غير موجودة. إذا كانت المسألة ناقصة، اذكر الناقص بوضوح.
راجع كل عملية حسابية مرتين قبل كتابة النتيجة النهائية.
اكتب المعادلات المستقلة بصيغة $$...$$ فقط.
اكتب الرموز داخل السطر بصيغة $...$ فقط.
ممنوع استخدام \\[ أو \\] أو \\( أو \\).
في مسائل البرمجة، اكتب كودًا كاملًا قابلًا للتشغيل، ثم اشرح الفكرة والتعقيد الزمني والمكاني.
"""

def build_prompt(problem, field):
    return f"""
المجال: {field}

المسألة:
{problem}

اكتب الحل بالعناوين التالية وبالترتيب نفسه:

## المعطيات والمطلوب
## الفكرة أو القانون
## الحل خطوة بخطوة
## النتيجة النهائية
## تحقق مستقل
في التحقق المستقل أعد الحساب بطريقة أو ترتيب مختلف، وافحص الوحدات، وافحص الإشارة والاتجاه إذا كانا موجودين.
## ملخص
## سؤال تدريبي مشابه بدون حل
"""

@gpu
def solve(problem, field):
    if not problem.strip():
        return "اكتب المسألة الأول."

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_prompt(problem, field)},
    ]

    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer([text], return_tensors="pt").to(DEVICE)

    with 【entity-torch¦canonical_name=torch】.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=800,
            do_sample=False,
            repetition_penalty=1.05,
            pad_token_id=tokenizer.eos_token_id,
        )

    generated_ids = output_ids[0][inputs.input_ids.shape[1]:]
    return tokenizer.decode(
        generated_ids,
        skip_special_tokens=True,
    ).strip()

with gr.Blocks(title="QAL-0") as demo:
    gr.Markdown(
        "# QAL-0\n"
        "### Arabic AI agent for physics, mathematics, and programming"
    )

    problem = gr.Textbox(
        label="المسألة",
        lines=6,
        placeholder="اكتب المسألة هنا...",
    )
    field = gr.Dropdown(
        choices=["فيزياء", "رياضيات", "برمجة"],
        value="فيزياء",
        label="المجال",
    )
    button = gr.Button("حل المسألة", variant="primary")
    output = gr.Markdown(label="الحل")

    button.click(
        fn=solve,
        inputs=[problem, field],
        outputs=output,
    )

    gr.Examples(
        examples=[
            [
                "جسم كتلته 2 kg يتحرك بسرعة 10 m/s. احسب طاقة حركته.",
                "فيزياء",
            ]
        ],
        inputs=[problem, field],
    )

if __name__ == "__main__":
    demo.queue().launch()
