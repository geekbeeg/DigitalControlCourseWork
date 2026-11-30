import cv2
import math
from ultralytics import YOLO
from .config import *
from .classes import *
import numpy as np

def isInsideOfBox(center, box):
    x1, y1, x2, y2 = box
    xCenter, yCenter = center
    return ((x1 < xCenter < x2) and (y1 < yCenter < y2))

def getClassId(clsName):
    match clsName:
        case 'gloves': return CLS_GLOVES
        case 'hand': return CLS_HAND
        case 'mask_down': return CLS_MASK_DOWN
        case 'mask_up': return CLS_MASK_UP
        case 'person': return CLS_PERSON
        case 'suit': return CLS_SUIT
        case 'suit_opened': return CLS_SUIT_OPENED

def getBoxColor(cls):
    if cls in (CLS_MASK_UP, CLS_SUIT_OPENED, CLS_HAND):
        return colors[1]       
    elif cls in (CLS_MASK_DOWN, CLS_GLOVES, CLS_SUIT):
        return colors[2]    
    else:
        return colors[3]      

def IntersectionOverUnion(box1, box2):
    x1p, y1p, x2p, y2p = box1[0],box1[1],box1[2],box1[3]
    x1s, y1s, x2s, y2s = box2[0],box2[1],box2[2],box2[3]
    Sp = (x2p - x1p) * (y2p - y1p)
    Ss = (x2s - x1s) * (y2s - y1s)

    width = 0
    height = 0
    if x1p < x1s:
        width = x2p - x1s
    elif x1p > x1s:
        width = x2s - x1p
    else:
        if x2p - x1p < x2s - x1s:
            width = x2p - x1p
        if x2p - x1p > x2s - x1s:
            width = x2s - x1s

    if y1p < y1s:
        height = y2p - y1s
    elif y1p > y1s:
        height = y2s - y1p
    else:
        if y2p - y1p < y2s - y1s:
            height = y2p - y1p
        if y2p - y1p > y2s - y1s:
            height = y2s - y1s

    IoU = (width*height) / ((Sp+Ss)-width*height)
    return IoU

def predictObject(model: YOLO, frame, device, conf):
    result = model(frame, conf=conf, device=device)[0]
    resultOnCPU = result.boxes.cpu()
    classIds = resultOnCPU.cls.numpy()
    probabilities = resultOnCPU.conf.numpy()
    boxesCoords = resultOnCPU.xyxy.numpy().astype(np.int32)
    boxesWH = resultOnCPU.xywh.numpy().astype(np.int32)

    persons = []
    equipment = []

    identifier = 0
    for cls, prob, coords, boxWH in zip(classIds, probabilities, boxesCoords, boxesWH):
        identifier += 1
        className = result.names[int(cls)]
        if className == "person":
            persons.append(Person(identifier, cls, prob, coords, boxWH, className))
        else:
            equipment.append(Box(identifier, cls, prob, coords, boxWH, className))
    return persons, equipment
            
def predictPose(model: YOLO, frame, persons, device, conf):
    result = model(frame, conf=conf, device=device)[0]
    poseBoxes = result.boxes.cpu().xyxy.numpy().astype(np.int32)
    poseCoords = result.keypoints.cpu().xy.numpy().astype(np.int32)

    poses = []

    identifier = 0
    for box, pose in zip(poseBoxes, poseCoords):
        maxIoU = 0
        persona: Person = None
        for person in persons:
            IoU = IntersectionOverUnion((box[0], box[1], box[2], box[3]), 
            (person.xStart, person.yStart, person.xEnd, person.yEnd))
            if IoU > maxIoU:
                persona = person
                maxIoU = IoU
        pose = pose.tolist()
        if persona:
            persona.nose = pose[0]
            persona.lEye = pose[1]
            persona.rEye = pose[2]
            persona.lEar = pose[3]
            persona.rEar = pose[4]
            persona.lShoulder = pose[5]
            persona.rShoulder = pose[6]
            persona.lElbow = pose[7]
            persona.rElbow = pose[8]
            persona.lWrist = pose[9]
            persona.rWrist = pose[10]
            persona.lHip = pose[11]
            persona.rHip = pose[12]
            persona.lKnee = pose[13]
            persona.rKnee = pose[14]
            persona.lAnkle = pose[15]
            persona.rAnkle = pose[16]

def setPersonColor(equipment: list[Box], persons: list[Person]):
    if INDICATION_PERSON_BASED:
        count = 2
        for person in persons:
            count += 1
            person.color = colors[len(colors)%count + 1]

    for ppe in equipment:
        
        if ppe.cls == CLS_GLOVES or ppe.cls == CLS_HAND:
            minDistR, minDistL = 10000, 10000
            minPerson = None
            for person in persons:
                if person.rWrist and person.lWrist:
                    distR = math.sqrt((ppe.centerX - person.rWrist[0])**2 + (ppe.centerY - person.rWrist[1])**2)
                    distL = math.sqrt((ppe.centerX - person.lWrist[0])**2 + (ppe.centerY - person.lWrist[1])**2)
                    if distR < minDistR and isInsideOfBox((ppe.centerX, ppe.centerY),
                          (person.xStart, person.yStart, person.xEnd, person.yEnd)):
                        minDistR = distR
                        minPerson = person
                    if distL < minDistL and isInsideOfBox((ppe.centerX, ppe.centerY),
                          (person.xStart, person.yStart, person.xEnd, person.yEnd)): 
                        minDistL = distL
                        minPerson = person
            if minPerson:
                minPerson.detections.append(ppe.cls)
                ppe.color = minPerson.color

        if ppe.cls == CLS_MASK_DOWN or ppe.cls == CLS_MASK_UP:
            minDist = 10000
            minPerson = None
            for person in persons:
                if person.nose:
                    dist = math.sqrt((ppe.centerX - person.nose[0])**2 + (ppe.centerY - person.nose[1])**2)
                    if dist < minDist and isInsideOfBox((ppe.centerX, ppe.centerY),
                          (person.xStart, person.yStart, person.xEnd, person.yEnd)):
                        minDist = dist
                        minPerson = person
            if minPerson:
                minPerson.detections.append(ppe.cls)
                ppe.color = minPerson.color

        if ppe.cls == CLS_SUIT or ppe.cls == CLS_SUIT_OPENED:
            minDist = 10000
            minPerson: Person = None
            for person in persons:
                if person.centerX and person.centerY:
                    dist = math.sqrt((ppe.centerX - person.centerX)**2 + (ppe.centerY - person.centerY)**2)
                    if dist < minDist and isInsideOfBox((ppe.centerX, ppe.centerY),
                          (person.xStart, person.yStart, person.xEnd, person.yEnd)):
                        minDist = dist
                        minPerson = person
            if minPerson:
                minPerson.detections.append(ppe.cls)
                ppe.color = minPerson.color

    if INDICATION_BOX_BASED:
        for person in persons:
            score = 0
            for ppe in person.detections:
                if ppe == CLS_GLOVES or ppe == CLS_MASK_DOWN or ppe == CLS_SUIT:
                    score += 3
                if ppe == CLS_HAND or ppe == CLS_MASK_UP or ppe == CLS_SUIT_OPENED:
                    score += 2
            if score >= SCORE_GREAT:
                person.color = COLOR_GREEN
            elif SCORE_GREAT > score >= SCORE_GOOD:
                person.color = COLOR_YELLOW
            else:
                person.color = COLOR_RED

def drawBoxes(equipment: list[Box], persons: list[Person], frame):
    # color = person.color
    if SHOW_BOX:
        for ppe in equipment:
            if INDICATION_BOX_BASED:
                color = getBoxColor(ppe.cls)
            else:
                color = ppe.color
            cv2.rectangle(frame, (ppe.xStart, ppe.yStart), (ppe.xEnd, ppe.yEnd), color, 1)
            cv2.putText(frame, ppe.clsName, (ppe.xStart, ppe.yStart+13), cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2)
            cv2.circle(frame, (ppe.centerX, ppe.centerY), 3, color, 3)
    
    if SHOW_PERSON:
        for person in persons:
            color = person.color
            cv2.rectangle(frame, (person.xStart, person.yStart), (person.xEnd, person.yEnd), color, 1)
            cv2.putText(frame, person.clsName, (person.xStart, person.yStart-13), cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2)
            cv2.circle(frame, (person.centerX, person.centerY), 3, color, 3)
            if SHOW_POSE:
                if INDICATION_BOX_BASED:
                    color = COLOR_GRAY
                for vertex in person:
                    if vertex:
                        x, y = vertex
                        cv2.circle(frame, (x, y), 3, color, 3)
                for p1, p2 in EDGES:
                    if person[p1] and person[p2]:
                        p1x, p1y = person[p1]
                        p2x, p2y = person[p2]
                        cv2.line(frame, (p1x, p1y), (p2x, p2y), color, thickness=2)
