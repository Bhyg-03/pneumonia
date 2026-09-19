from pptx import Presentation
from pptx.util import Inches, Pt
import sys

def update_presentation(input_path, output_path):
    try:
        prs = Presentation(input_path)
        
        # We want to add content to Slide 7 (index 6)
        # Based on the read_ppt output, Slide 7 had no text.
        slide = prs.slides[6]
        
        # Add a title if it doesn't have one, or use the existing one
        # Since it's blank, let's add a title and a content box
        
        # Try to find a title placeholder
        title_shape = None
        for shape in slide.shapes:
            if shape.is_placeholder:
                title_shape = shape
                break
        
        if title_shape:
            title_shape.text = "7. Implementation Progress"
        else:
            # Manually add title
            txBox = slide.shapes.add_textbox(Inches(0.5), Inches(0.2), Inches(9), Inches(1))
            tf = txBox.text_frame
            p = tf.paragraphs[0]
            p.text = "7. Implementation Progress"
            p.font.bold = True
            p.font.size = Pt(36)

        # Add a content box for the details
        body_box = slide.shapes.add_textbox(Inches(0.5), Inches(1.2), Inches(9), Inches(5))
        tf = body_box.text_frame
        tf.word_wrap = True
        
        # Point 1: Localization
        p = tf.add_paragraph()
        p.text = "• Localization Module: Successfully implemented and trained YOLO11n using the RSNA dataset."
        p.space_after = Pt(12)
        
        # Point 2: Preprocessing
        p = tf.add_paragraph()
        p.text = "• Medical Imaging Pipeline: Developed robust DICOM preprocessing including MONOCHROME1 correction and 1st-99th percentile normalization to handle X-ray intensity variations."
        p.space_after = Pt(12)
        
        # Point 3: Validation
        p = tf.add_paragraph()
        p.text = "• Evaluation Metrics: Integrated mAP50 and mAP50-95 validation to ensure precise lesion localization."
        p.space_after = Pt(12)
        
        # Point 4: Full-stack Integration
        p = tf.add_paragraph()
        p.text = "• System Architecture: Developed a functional end-to-end pipeline with a FastAPI backend and a React-based frontend for user interaction."
        p.space_after = Pt(12)

        prs.save(output_path)
        print(f"Successfully updated PPT and saved to {output_path}")
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    update_presentation(sys.argv[1], sys.argv[2])
