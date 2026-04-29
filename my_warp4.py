import numpy as np
import time

def warp_vectorized_nn(image: np.ndarray, 
                        angle_deg: float, 
                        scale_x: float, 
                        scale_y: float) -> np.ndarray:
    """
    מבצע טרנספורמציה וקטורית עם אינטרפולציית השכן הקרוב (Nearest Neighbor).
    """
    H, W, C = image.shape
    cx, cy = W / 2.0, H / 2.0
    
    # חישוב קבועים לטרנספורמציה הפוכה
    angle_rad = np.deg2rad(angle_deg)
    cos_a, sin_a = np.cos(angle_rad), np.sin(angle_rad)
    inv_sx, inv_sy = 1.0 / scale_x, 1.0 / scale_y
    
    # יצירת רשת קואורדינטות של תמונת היעד (Target Grid)
    # אנו מוסיפים 0.5 כדי להתייחס למרכז הפיקסל לפי ההנחיות
    yy, xx = np.mgrid[0.5:H+0.5, 0.5:W+0.5]
    
    # העברה למערכת צירים שמרכזה ב-(0,0)
    x_dest = xx.flatten() - cx
    y_dest = yy.flatten() - cy
    
    # החלת טרנספורמציה הפוכה: ביטול סיבוב ואז ביטול מתיחה
    x_rot = cos_a * x_dest + sin_a * y_dest
    y_rot = -sin_a * x_dest + cos_a * y_dest
    
    # חזרה למערכת צירים של תמונת המקור (Source)
    x_src = (x_rot * inv_sx + cx) - 0.5
    y_src = (y_rot * inv_sy + cy) - 0.5
    
    # Nearest Neighbor: עיגול לערך השלם הקרוב ביותר
    x_nearest = np.round(x_src).astype(int)
    y_nearest = np.round(y_src).astype(int)
    
    # יצירת מסיכה לפיקסלים שנמצאים בתוך גבולות התמונה המקורית
    mask = (x_nearest >= 0) & (x_nearest < W) & (y_nearest >= 0) & (y_nearest < H)
    
    output = np.zeros_like(image)
    
    # השמת ערכים בצורה וקטורית
    output[yy.flatten()[mask].astype(int), xx.flatten()[mask].astype(int)] = \
        image[y_nearest[mask], x_nearest[mask]]
        
    return output

def warp_vectorized_bilinear(image: np.ndarray, 
                               angle_deg: float, 
                               scale_x: float, 
                               scale_y: float) -> np.ndarray:
    """
    מבצע טרנספורמציה וקטורית עם אינטרפולציה ביליניארית.
    """
    H, W, C = image.shape
    cx, cy = W / 2.0, H / 2.0
    
    angle_rad = np.deg2rad(angle_deg)
    cos_a, sin_a = np.cos(angle_rad), np.sin(angle_rad)
    inv_sx, inv_sy = 1.0 / scale_x, 1.0 / scale_y
    
    # יצירת רשת קואורדינטות
    yy, xx = np.mgrid[0.5:H+0.5, 0.5:W+0.5]
    x_dest, y_dest = xx.flatten() - cx, yy.flatten() - cy
    
    # חישוב מיקום מקור רציף
    x_src = (cos_a * x_dest + sin_a * y_dest) * inv_sx + cx - 0.5
    y_src = (-sin_a * x_dest + cos_a * y_dest) * inv_sy + cy - 0.5
    
    # מציאת 4 שכנים לכל נקודה
    x0 = np.floor(x_src).astype(int)
    x1 = x0 + 1
    y0 = np.floor(y_src).astype(int)
    y1 = y0 + 1
    
    # מסיכה לוודא שכל 4 השכנים בתוך התמונה
    mask = (x0 >= 0) & (x1 < W) & (y0 >= 0) & (y1 < H)
    
    output = np.zeros_like(image)
    
    # חישוב מרחקים (dx, dy) לצורך משקלים
    dx = x_src[mask] - x0[mask]
    dy = y_src[mask] - y0[mask]
    
    # שליפת ערכי הפיקסלים של השכנים בבת אחת
    v00 = image[y0[mask], x0[mask]]
    v01 = image[y0[mask], x1[mask]]
    v10 = image[y1[mask], x0[mask]]
    v11 = image[y1[mask], x1[mask]]
    
    # חישוב משקלים
    w00 = (1 - dx) * (1 - dy)
    w01 = dx * (1 - dy)
    w10 = (1 - dx) * dy
    w11 = dx * dy
    
    # שקלול סופי (הרחבת ממד המשקלים ל-3 ערוצי צבע)
    res = (w00[:, None] * v00 + w01[:, None] * v01 + 
           w10[:, None] * v10 + w11[:, None] * v11)
    
    output[yy.flatten()[mask].astype(int), xx.flatten()[mask].astype(int)] = res.astype(np.uint8)
    return output