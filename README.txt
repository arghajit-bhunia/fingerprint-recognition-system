Fingerprint Recognition and Restoration System

1. pip install -r requirements.txt
2. python fingerprint_system.py demo        (no dataset needed; creates demo_result.png)
3. Download SOCOFing from Kaggle (ruizgara/socofing), unzip here, then:
   python fingerprint_system.py enroll SOCOFing/Real --limit 100
   python fingerprint_system.py identify SOCOFing/Altered/Altered-Easy/100__M_Left_index_finger_CR.BMP
   python fingerprint_system.py evaluate SOCOFing/Real SOCOFing/Altered/Altered-Easy
