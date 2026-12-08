from fpdf import FPDF
from datetime import datetime
import uuid
import matplotlib.pyplot as plt
import os
from PIL import Image


def generate_report(
    patient_name,
    age,
    diagnosis,
    confidence,
    num_slices,
    classes,
    probabilities,
    mri_image,
    heatmap_image,
    region_scores
):

    report_id = "ADP-" + datetime.now().strftime("%Y%m%d") + "-" + str(uuid.uuid4())[:6]

    chart_path = "prob_chart.png"

    # -------------------------
    # Probability Chart
    # -------------------------

    plt.figure(figsize=(6,4))
    plt.bar(classes, probabilities)
    plt.ylabel("Probability")
    plt.title("AI Probability Distribution")
    plt.xticks(rotation=25)
    plt.tight_layout()
    plt.savefig(chart_path)
    plt.close()

    # -------------------------
    # Create PDF
    # -------------------------

    pdf = FPDF()
    pdf.add_page()

    pdf.set_font("Arial","B",18)
    pdf.cell(0,10,"AD-DETECT PRO",ln=True,align="C")

    pdf.set_font("Arial","",12)
    pdf.cell(0,8,"AI-Assisted Neuroimaging Analysis Report",ln=True,align="C")

    pdf.ln(5)

    # -------------------------
    # Patient Info
    # -------------------------

    pdf.set_font("Arial","B",14)
    pdf.cell(0,10,"Patient Information",ln=True)

    pdf.set_font("Arial","",12)
    pdf.cell(0,8,f"Patient Name: {patient_name}",ln=True)
    pdf.cell(0,8,f"Age: {age}",ln=True)
    pdf.cell(0,8,f"MRI Slices Analyzed: {num_slices}",ln=True)
    pdf.cell(0,8,f"Study Date: {datetime.now().strftime('%Y-%m-%d %H:%M')}",ln=True)
    pdf.cell(0,8,f"Report ID: {report_id}",ln=True)

    pdf.ln(5)

    # -------------------------
    # AI Analysis
    # -------------------------

    pdf.set_font("Arial","B",14)
    pdf.cell(0,10,"AI Analysis",ln=True)

    pdf.set_font("Arial","",12)
    pdf.cell(0,8,f"Predicted Condition: {diagnosis}",ln=True)
    pdf.cell(0,8,f"Confidence: {round(confidence*100,2)}%",ln=True)

    pdf.ln(5)

    # -------------------------
    # Probability Table
    # -------------------------

    pdf.set_font("Arial","B",12)

    pdf.cell(80,8,"Condition",border=1)
    pdf.cell(40,8,"Probability",border=1,ln=True)

    pdf.set_font("Arial","",12)

    for c,p in zip(classes, probabilities):
        pdf.cell(80,8,c,border=1)
        pdf.cell(40,8,str(round(float(p),4)),border=1,ln=True)

    pdf.ln(5)

    if os.path.exists(chart_path):
        pdf.image(chart_path,x=30,w=150)
        pdf.ln(5)

    # -------------------------
    # MRI Image
    # -------------------------

    mri_path = "mri_slice.png"
    mri_image.save(mri_path)

    pdf.set_font("Arial","B",14)
    pdf.cell(0,10,"Representative MRI Slice",ln=True)

    pdf.image(mri_path,x=40,w=120)

    pdf.ln(5)

    # -------------------------
    # Heatmap
    # -------------------------

    heatmap_path = "heatmap.png"
    Image.fromarray(heatmap_image).save(heatmap_path)

    pdf.set_font("Arial","B",14)
    pdf.cell(0,10,"AI Attention Map (Grad-CAM)",ln=True)

    pdf.image(heatmap_path,x=40,w=120)

    pdf.ln(5)

    # -------------------------
    # Region Analysis
    # -------------------------

    pdf.set_font("Arial","B",14)
    pdf.cell(0,10,"Brain Region Attention Analysis",ln=True)

    pdf.set_font("Arial","",12)

    for r,score in region_scores.items():
        pdf.cell(0,8,f"{r}: {round(score*100,2)}%",ln=True)

    pdf.ln(5)

    # -------------------------
    # Findings
    # -------------------------

    pdf.set_font("Arial","B",14)
    pdf.cell(0,10,"Findings",ln=True)

    pdf.set_font("Arial","",12)

    pdf.multi_cell(
        0,
        8,
        "Activation maps indicate regions contributing to the model prediction. "
        "Highlighted areas correspond to structural patterns associated with "
        "neurodegenerative change."
    )

    pdf.ln(3)

    # -------------------------
    # Impression
    # -------------------------

    pdf.set_font("Arial","B",14)
    pdf.cell(0,10,"Impression",ln=True)

    pdf.set_font("Arial","",12)

    pdf.multi_cell(
        0,
        8,
        f"AI findings are consistent with {diagnosis}. "
        "Correlation with neurological assessment is recommended."
    )

    pdf.ln(3)

    # -------------------------
    # Limitations
    # -------------------------

    pdf.set_font("Arial","B",14)
    pdf.cell(0,10,"System Limitations",ln=True)

    pdf.set_font("Arial","",12)

    pdf.multi_cell(
        0,
        8,
        "This AI analysis provides decision-support insights and should not "
        "replace professional medical diagnosis."
    )

    pdf_bytes = bytes(pdf.output(dest="S"))

    return pdf_bytes