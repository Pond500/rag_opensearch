# app/text_extractor.py
"""
ฟังก์ชันสำหรับดึงข้อความจากไฟล์ประเภทต่างๆ (.txt, .docx)
"""

from typing import List, Dict, Any
from docx import Document
import io


def extract_text_from_txt(file_bytes: bytes) -> List[Dict[str, Any]]:
    """
    ดึงข้อความจากไฟล์ .txt
    
    Args:
        file_bytes: ไฟล์ในรูปแบบ bytes
        
    Returns:
        List of dict ที่มี 'text' และ 'page_number' (สำหรับ txt จะมีแค่ page 1)
    """
    try:
        # แปลง bytes เป็น string (รองรับ UTF-8)
        text = file_bytes.decode('utf-8')
        
        # ตัดช่องว่างและตรวจสอบว่ามีข้อความ
        text = text.strip()
        
        if not text:
            print("[Warning] TXT file is empty")
            return []
        
        # คืนค่าในรูปแบบเดียวกับ PDF (เพื่อความสม่ำเสมอ)
        return [{
            'text': text,
            'page_number': 1
        }]
        
    except UnicodeDecodeError as e:
        print(f"[Error] Failed to decode TXT file as UTF-8: {e}")
        # ลองใช้ encoding อื่น
        try:
            text = file_bytes.decode('windows-1252')
            return [{
                'text': text.strip(),
                'page_number': 1
            }]
        except Exception as e2:
            print(f"[Error] Failed to decode TXT file: {e2}")
            return []
    except Exception as e:
        print(f"[Error] Failed to extract text from TXT: {e}")
        return []


def extract_text_from_docx(file_bytes: bytes) -> List[Dict[str, Any]]:
    """
    ดึงข้อความจากไฟล์ .docx
    
    Args:
        file_bytes: ไฟล์ในรูปแบบ bytes
        
    Returns:
        List of dict ที่มี 'text' และ 'page_number'
        (DOCX ไม่มี page break ชัดเจน จึงคืนทั้งหมดเป็น page 1)
    """
    try:
        # สร้าง BytesIO object เพื่อให้ python-docx อ่านได้
        docx_stream = io.BytesIO(file_bytes)
        
        # เปิด document
        doc = Document(docx_stream)
        
        # ดึงข้อความจากทุก paragraph
        paragraphs = []
        for para in doc.paragraphs:
            text = para.text.strip()
            if text:  # เอาแค่ paragraph ที่มีข้อความ
                paragraphs.append(text)
        
        # รวมข้อความทั้งหมด
        full_text = '\n'.join(paragraphs)
        
        if not full_text.strip():
            print("[Warning] DOCX file has no text content")
            return []
        
        # คืนค่าในรูปแบบเดียวกับ PDF
        # หมายเหตุ: DOCX ไม่มี concept ของ "page" ที่ชัดเจน
        # ถ้าต้องการแบ่งเป็นหลาย chunk ตามความยาว สามารถทำได้
        # แต่ตอนนี้เราจะคืนทั้งหมดเป็น "page 1"
        return [{
            'text': full_text,
            'page_number': 1
        }]
        
    except Exception as e:
        print(f"[Error] Failed to extract text from DOCX: {e}")
        import traceback
        traceback.print_exc()
        return []


def get_text_from_file(file_bytes: bytes, file_extension: str) -> List[Dict[str, Any]]:
    """
    ฟังก์ชันหลักสำหรับดึงข้อความจากไฟล์ตาม extension
    
    Args:
        file_bytes: ไฟล์ในรูปแบบ bytes
        file_extension: นามสกุลไฟล์ (เช่น '.txt', '.docx', '.pdf')
        
    Returns:
        List of dict ที่มี 'text' และ 'page_number'
    """
    file_extension = file_extension.lower()
    
    if file_extension == '.txt':
        return extract_text_from_txt(file_bytes)
    elif file_extension == '.docx':
        return extract_text_from_docx(file_bytes)
    else:
        print(f"[Error] Unsupported file extension: {file_extension}")
        return []
