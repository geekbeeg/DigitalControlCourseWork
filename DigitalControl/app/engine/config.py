from pathlib import Path
CURRENT_DIR = Path(__file__).resolve().parent
# C:/VScode/Python/Django/DigitalControl/DigitalControl/app/engine/detect.pt
MODEL_OBJECT_DETECT = str(CURRENT_DIR / "detect.pt")
MODEL_POSE = str(CURRENT_DIR / "yolo26n-pose.pt")
MODEL_FIRE_DETECT = ""

CONF_OBJECT_DETECT = 0.5
CONF_POSE = 0.5
CONF_POSE_DETECT = 0.5

# C:/Users/darth/Documents/УГНТУ/welding/welding_2.mp4
VIDEO_PATH = ""
SAVE_FRAGMENTS = 1
PRODUCE_EVERY_FRAME = 1
DEVICE = 0

SHOW_POSE = 1
SHOW_BOX = 1
SHOW_PERSON = 1

INDICATION_PERSON_BASED = 0
INDICATION_BOX_BASED = 1

COLOR_RED    = (0, 0, 255)
COLOR_YELLOW = (0, 255, 255)
COLOR_GREEN  = (0, 255, 0)
COLOR_GRAY   = (128, 128, 128)
COLOR_WHITE   = (255, 255, 255)
COLOR_CYAN   = (255, 255, 0)
COLOR_PINK   = (255, 0, 255)
COLOR_BLUE   = (255, 0, 0)
COLOR_DARK   = (0, 0, 0)
colors = [COLOR_RED, COLOR_YELLOW, COLOR_GREEN, COLOR_GRAY, COLOR_WHITE,
          COLOR_CYAN, COLOR_PINK, COLOR_BLUE, COLOR_DARK]

CLS_GLOVES = 0
CLS_HAND = 1
CLS_MASK_DOWN = 2
CLS_MASK_UP = 3
CLS_PERSON = 4
CLS_SUIT = 5
CLS_SUIT_OPENED = 6

SCORE_GREAT = 9
SCORE_GOOD = 4
SCORE_BAD = 2

EDGES = [
    (0, 1), (0, 2), (1, 3), (2, 4),    
    (5, 6),                            
    (5, 7), (7, 9),                    
    (6, 8), (8, 10),                   
    (5, 11), (6, 12), (11, 12),        
    (11, 13), (13, 15),                
    (12, 14), (14, 16)                 
]