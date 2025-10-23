import model
import numpy as np

image_path = "27.png"
model_version = "new.pth"
coordinates, scale = model.startup(model_version, image_path)

def project_point_onto_line(P, A, B):
    AP = P - A
    AB = B - A
    t = np.dot(AP, AB) / np.dot(AB, AB)
    projection = A + t * AB
    return projection


def wits_measure(A, B, E1, E2):
    proj_A = project_point_onto_line(A, E1, E2)
    proj_B = project_point_onto_line(B, E1, E2)
    return np.linalg.norm(proj_A - proj_B)

def distance(p1, p2):
    p1 = np.array(p1)
    p2 = np.array(p2)
    return np.linalg.norm(p2 - p1)

def angle(p1, p2, q1, q2):
    p1 = np.array(p1)
    p2 = np.array(p2)
    q1 = np.array(q1)
    q2 = np.array(q2)

    v1 = p2 - p1
    v2 = q2 - q1

    unit_v1 = v1 / np.linalg.norm(v1)
    unit_v2 = v2 / np.linalg.norm(v2)

    cos_theta = np.clip(np.dot(unit_v1, unit_v2), -1.0, 1.0)

    angle_rad = np.arccos(cos_theta)
    angle_deg = np.degrees(angle_rad)
    return angle_deg


def calculate_results(coordinates, scale):
    SNA_angle   =       angle(coordinates[0],  coordinates[14], coordinates[17], coordinates[14])
    SNB_angle   =       angle(coordinates[3],  coordinates[14], coordinates[17], coordinates[14])
    ANB_angle   =       angle(coordinates[0],  coordinates[14], coordinates[3],  coordinates[14])
    SNPog_angle =       angle(coordinates[15], coordinates[14], coordinates[17], coordinates[14])
    Beta_angle = 90 -   angle(coordinates[0],  coordinates[3],  coordinates[4],  coordinates[3])
    NSLNL_angle =       angle(coordinates[14], coordinates[17], coordinates[2],  coordinates[16])
    NSLML_angle =       angle(coordinates[14], coordinates[17], coordinates[7],  coordinates[8])
    NLML_angle =        angle(coordinates[2],  coordinates[16], coordinates[7],  coordinates[8])
    Go_angle =          angle(coordinates[13], coordinates[8],  coordinates[4],  coordinates[8])
    INSL_angle =        angle(coordinates[12], coordinates[11], coordinates[17], coordinates[14])
    INL_angle =         angle(coordinates[12], coordinates[11], coordinates[16], coordinates[2])
    IML_angle =         angle(coordinates[8],  coordinates[13], coordinates[9],  coordinates[10])
    II_angle =          angle(coordinates[10], coordinates[9],  coordinates[11], coordinates[12])

    wits_number = wits_measure(coordinates[0], coordinates[3], coordinates[5], coordinates[6]) / (scale/100)

    SeN_distance = distance(coordinates[14], coordinates[18]) / (scale/100)
    A1Pns_distance = distance(coordinates[1], coordinates[16]) / (scale/100)
    GoGn_distance = distance(coordinates[7], coordinates[8]) / (scale/100)
    Nvh = SeN_distance * 0.7
    Nnh = SeN_distance + 6 * (scale/100)
    IVL = distance(coordinates[8], coordinates[17]) / distance(coordinates[13], coordinates[14])


    print(f"∠SNA = {SNA_angle:.2f}°")
    print(f"∠SNB = {SNB_angle:.2f}°")
    print(f"∠ANB = {ANB_angle:.2f}°")
    print(f"∠SNPog = {SNPog_angle:.2f}°")
    print(f"∠Beta = {Beta_angle:.2f}°")
    print(f"число Wits = {wits_number:.2f} мм.")
    print(f"SeN = {SeN_distance:.2f} мм.")
    print(f"GoGN = {GoGn_distance:.2f} мм.")
    print(f"A1PNS = {A1Pns_distance:.2f} мм.")
    print(f"Nвч = {Nvh:.2f} мм.")
    print(f"Nнч = {Nnh:.2f} мм.")
    print(f"Ивл = {IVL:.2f}")
    print(f"∠NSL-NL = {NSLNL_angle:.2f}°")
    print(f"∠NSL-ML = {NSLML_angle:.2f}°")
    print(f"∠NL-ML = {NLML_angle:.2f}°")
    print(f"∠Go = {Go_angle:.2f}°")
    print(f"∠I-NSL = {INSL_angle:.2f}°")
    print(f"∠I-NL = {INL_angle:.2f}°")
    print(f"∠I-ML = {IML_angle:.2f}°")
    print(f"∠I-I = {II_angle:.2f}°\n\n\n")


print (coordinates)
calculate_results(coordinates, scale)
