"""
PDF Service for AI Resume Tailor & GitHub Proof Engine
Compiles a clean, single-column, ATS-compliant PDF from structured TailoredResumeOutput.
Uses ReportLab to guarantee valid selectable vector text, standard fonts, and ATS parsing accuracy.
"""

import os
import uuid
import html
import logging
from typing import Optional
from reportlab.lib.pagesizes import letter
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    HRFlowable,
    Table,
    TableStyle
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT, TA_JUSTIFY

from app.gemini_service import TailoredResumeOutput

logger = logging.getLogger(__name__)

# Ensure output directory exists
PDF_OUTPUT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "uploads", "generated_pdfs"))
os.makedirs(PDF_OUTPUT_DIR, exist_ok=True)


def escape_text(text: Optional[str]) -> str:
    """Escapes XML/HTML entities for ReportLab Paragraph markup."""
    if not text:
        return ""
    # ReportLab needs <, >, & escaped
    return html.escape(str(text))


def generate_ats_pdf(tailored_resume: TailoredResumeOutput, output_filename: Optional[str] = None) -> str:
    """
    Renders an ATS-compliant, single-column PDF.
    Returns the absolute path to the generated PDF file.
    """
    if not output_filename:
        output_filename = f"tailored_resume_{uuid.uuid4().hex[:10]}.pdf"
    
    file_path = os.path.join(PDF_OUTPUT_DIR, output_filename)

    # 0.5 inch margins around document (36 points)
    margin = 36
    doc = SimpleDocTemplate(
        file_path,
        pagesize=letter,
        leftMargin=margin,
        rightMargin=margin,
        topMargin=margin,
        bottomMargin=margin
    )

    story = []
    styles = getSampleStyleSheet()

    # Define ATS-optimized paragraph styles
    name_style = ParagraphStyle(
        'ResumeName',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=18,
        leading=22,
        alignment=TA_CENTER,
        textColor=colors.HexColor('#0f172a'),
        spaceAfter=4
    )

    contact_style = ParagraphStyle(
        'ResumeContact',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=9,
        leading=13,
        alignment=TA_CENTER,
        textColor=colors.HexColor('#475569'),
        spaceAfter=10
    )

    section_heading = ParagraphStyle(
        'ResumeSectionHeading',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=11,
        leading=14,
        alignment=TA_LEFT,
        textColor=colors.HexColor('#0f172a'),
        spaceBefore=8,
        spaceAfter=3,
        keepWithNext=True
    )

    job_title_style = ParagraphStyle(
        'ResumeJobTitle',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=10,
        leading=13,
        textColor=colors.HexColor('#1e293b')
    )

    job_sub_style = ParagraphStyle(
        'ResumeJobSub',
        parent=styles['Normal'],
        fontName='Helvetica-Oblique',
        fontSize=9.5,
        leading=13,
        textColor=colors.HexColor('#475569')
    )

    date_style = ParagraphStyle(
        'ResumeDate',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=9,
        leading=13,
        alignment=TA_RIGHT,
        textColor=colors.HexColor('#64748b')
    )

    body_style = ParagraphStyle(
        'ResumeBody',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=9.5,
        leading=13.5,
        alignment=TA_LEFT,
        textColor=colors.HexColor('#1e293b'),
        spaceAfter=4
    )

    bullet_style = ParagraphStyle(
        'ResumeBullet',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=9,
        leading=13,
        leftIndent=14,
        firstLineIndent=-10,
        alignment=TA_LEFT,
        textColor=colors.HexColor('#1e293b'),
        spaceAfter=3
    )

    tag_style = ParagraphStyle(
        'ResumeTag',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=8,
        leading=11,
        textColor=colors.HexColor('#2563eb')
    )

    # 1. Contact Header
    contact = tailored_resume.contact_info
    story.append(Paragraph(escape_text(contact.name or "CANDIDATE NAME"), name_style))

    contact_parts = []
    if contact.location:
        contact_parts.append(escape_text(contact.location))
    if contact.email:
        contact_parts.append(f'<a href="mailto:{escape_text(contact.email)}">{escape_text(contact.email)}</a>')
    if contact.phone:
        contact_parts.append(escape_text(contact.phone))
    if contact.linkedin:
        contact_parts.append(f'<a href="{escape_text(contact.linkedin)}">LinkedIn</a>')
    if contact.github:
        contact_parts.append(f'<a href="{escape_text(contact.github)}">GitHub</a>')
    if contact.portfolio:
        contact_parts.append(f'<a href="{escape_text(contact.portfolio)}">Portfolio</a>')

    story.append(Paragraph(" • ".join(contact_parts), contact_style))
    story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor('#94a3b8'), spaceAfter=8))

    # 2. Professional Summary
    if tailored_resume.tailored_summary:
        story.append(Paragraph("PROFESSIONAL SUMMARY", section_heading))
        story.append(HRFlowable(width="100%", thickness=0.5, color=colors.HexColor('#cbd5e1'), spaceAfter=4))
        story.append(Paragraph(escape_text(tailored_resume.tailored_summary), body_style))
        story.append(Spacer(1, 6))

    # 3. Technical Skills
    if tailored_resume.skills_categorized:
        story.append(Paragraph("TECHNICAL SKILLS", section_heading))
        story.append(HRFlowable(width="100%", thickness=0.5, color=colors.HexColor('#cbd5e1'), spaceAfter=4))
        for category, skills in tailored_resume.skills_categorized.items():
            if skills:
                skill_line = f"<b>{escape_text(category)}:</b> {escape_text(', '.join(skills))}"
                story.append(Paragraph(skill_line, body_style))
        story.append(Spacer(1, 6))

    # 4. Work Experience
    if tailored_resume.tailored_work_history:
        story.append(Paragraph("PROFESSIONAL EXPERIENCE", section_heading))
        story.append(HRFlowable(width="100%", thickness=0.5, color=colors.HexColor('#cbd5e1'), spaceAfter=6))

        for job in tailored_resume.tailored_work_history:
            # 2-column header row: [Role, Company] on left, [Location, Dates] on right
            left_text = f"<b>{escape_text(job.role)}</b> | {escape_text(job.company)}"
            right_text = f"{escape_text(job.location)}  ({escape_text(job.start_date)} - {escape_text(job.end_date)})"
            
            table_data = [
                [Paragraph(left_text, job_title_style), Paragraph(right_text, date_style)]
            ]
            header_table = Table(table_data, colWidths=[360, 180])
            header_table.setStyle(TableStyle([
                ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
                ('LEFTPADDING', (0,0), (-1,-1), 0),
                ('RIGHTPADDING', (0,0), (-1,-1), 0),
                ('TOPPADDING', (0,0), (-1,-1), 0),
                ('BOTTOMPADDING', (0,0), (-1,-1), 2),
            ]))
            story.append(header_table)

            # Bullets
            for bullet in job.bullets:
                bullet_text = f"• {escape_text(bullet.tailored)}"
                story.append(Paragraph(bullet_text, bullet_style))

            story.append(Spacer(1, 4))
        story.append(Spacer(1, 4))

    # 5. Verified GitHub Projects (Proof Engine)
    if tailored_resume.tailored_projects:
        story.append(Paragraph("PROJECTS & TECHNICAL PROOF (GITHUB VERIFIED)", section_heading))
        story.append(HRFlowable(width="100%", thickness=0.5, color=colors.HexColor('#cbd5e1'), spaceAfter=6))

        for proj in tailored_resume.tailored_projects:
            proj_title = f"<b>{escape_text(proj.name)}</b>"
            if proj.role_or_repo:
                proj_title += f" ({escape_text(proj.role_or_repo)})"
            if proj.link:
                proj_title += f' | <a href="{escape_text(proj.link)}">{escape_text(proj.link)}</a>'
            
            stack_text = f"<i>Stack: {escape_text(', '.join(proj.tech_stack))}</i>" if proj.tech_stack else ""

            proj_table = Table([
                [Paragraph(proj_title, job_title_style), Paragraph(stack_text, date_style)]
            ], colWidths=[340, 200])
            proj_table.setStyle(TableStyle([
                ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
                ('LEFTPADDING', (0,0), (-1,-1), 0),
                ('RIGHTPADDING', (0,0), (-1,-1), 0),
                ('TOPPADDING', (0,0), (-1,-1), 0),
                ('BOTTOMPADDING', (0,0), (-1,-1), 2),
            ]))
            story.append(proj_table)

            for bullet in proj.bullets:
                bullet_content = f"• {escape_text(bullet.tailored)}"
                story.append(Paragraph(bullet_content, bullet_style))

            story.append(Spacer(1, 4))
        story.append(Spacer(1, 4))

    # 6. Education
    if tailored_resume.tailored_education:
        story.append(Paragraph("EDUCATION", section_heading))
        story.append(HRFlowable(width="100%", thickness=0.5, color=colors.HexColor('#cbd5e1'), spaceAfter=4))
        for edu in tailored_resume.tailored_education:
            edu_left = f"<b>{escape_text(edu.degree)}</b> in {escape_text(edu.field_of_study)} - {escape_text(edu.institution)}"
            edu_right = f"{escape_text(edu.graduation_date)}"
            if edu.gpa:
                edu_right += f" | GPA: {escape_text(edu.gpa)}"

            edu_table = Table([
                [Paragraph(edu_left, body_style), Paragraph(edu_right, date_style)]
            ], colWidths=[380, 160])
            edu_table.setStyle(TableStyle([
                ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
                ('LEFTPADDING', (0,0), (-1,-1), 0),
                ('RIGHTPADDING', (0,0), (-1,-1), 0),
                ('TOPPADDING', (0,0), (-1,-1), 0),
                ('BOTTOMPADDING', (0,0), (-1,-1), 2),
            ]))
            story.append(edu_table)
        story.append(Spacer(1, 6))

    # 7. Certifications
    if tailored_resume.tailored_certifications:
        story.append(Paragraph("CERTIFICATIONS & CREDENTIALS", section_heading))
        story.append(HRFlowable(width="100%", thickness=0.5, color=colors.HexColor('#cbd5e1'), spaceAfter=4))
        cert_items = [f"• {escape_text(c)}" for c in tailored_resume.tailored_certifications]
        for c in cert_items:
            story.append(Paragraph(c, bullet_style))

    # Build the document
    doc.build(story)
    logger.info(f"Generated ATS PDF saved at {file_path}")
    return file_path
