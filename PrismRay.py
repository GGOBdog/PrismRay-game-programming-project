import pygame
import numpy as np
import math
import sys

# ==========================================
# 1. 전역 윈도우 및 색상
# ==========================================
SCREEN_WIDTH = 1000
SCREEN_HEIGHT = 700
FPS = 60

COLOR_BG = (15, 18, 25)
COLOR_WHITE = (240, 240, 240)
COLOR_GRAY = (80, 85, 95)
COLOR_LASER = (255, 50, 80)
COLOR_LASER_WEAK = (255, 120, 140)

COLOR_MIRROR = (100, 200, 255)
COLOR_GLASS = (120, 220, 180, 100) # 반투명 유리
COLOR_SLIT = (220, 180, 80)
COLOR_OBSTACLE = (120, 60, 60)

COLOR_TARGET = (50, 255, 120)
COLOR_TARGET_HIT = (255, 230, 80)

# ==========================================
# 2. 기하학 및 물리 베이스 (PolygonModel)
# [Mathematics_06, Practice_04]
# ==========================================
class PolygonModel:
    def __init__(self, points, x, y, rotation=0.0, obj_type="obstacle", is_movable=True):
        self.points = [np.array(p, dtype=float) for p in points]
        self.x = float(x)
        self.y = float(y)
        self.rotation = float(rotation)
        self.obj_type = obj_type         # 'mirror(반사)', 'glass(굴절)', 'slit(회절)', 'obstacle(장애물)'
        self.is_movable = is_movable
        self.refractive_index = 1.5 if obj_type == "glass" else 1.0 # 유리인 경우에만 굴절률 1.5

    def transformed(self):
        """2D 아핀 변환(회전 + 평행이동) -> 월드 좌표 산출"""
        c, s = math.cos(self.rotation), math.sin(self.rotation) # 회전 행렬 성분
        R = np.array([[c, -s], [s, c]]) # 회전 행렬
        pos = np.array([self.x, self.y])    # 평행이동 벡터
        return [np.dot(R, p) + pos for p in self.points]    # 로컬 기준 회전 후 평행이동

    def get_edges(self):
        """다각형의 모든 변 리스트 반환"""
        pts = self.transformed()    # 꼭짓점 가져오기
        edges = []
        n = len(pts)
        for i in range(n):
            edges.append((pts[i], pts[(i + 1) % n]))    # i와 i+1번째 꼭짓점 연결하는 엣지 순차적으로 생성
        return edges

    def contains_point(self, px, py):   # px, py: 마우스 클릭 좌표
        """마우스 클릭 판정을 위한 점, 다각형 내부 및 외부 검사"""
        pts = self.transformed()
        inside = False
        n = len(pts)
        j = n - 1
        for i in range(n):
            if ((pts[i][1] > py) != (pts[j][1] > py)) and \
               (px < (pts[j][0] - pts[i][0]) * (py - pts[i][1]) / (pts[j][1] - pts[i][1]) + pts[i][0]):
                inside = not inside # Pi와 Pj 사이 직선의 방정식, 점이 다각형 내부에 있는지 여부를 토글
            j = i
        return inside

    def draw(self, screen, is_selected=False):
        pts = self.transformed()
        int_pts = [(int(p[0]), int(p[1])) for p in pts]
        
        # 오브젝트 종류별 렌더링
        if self.obj_type == "mirror":
            pygame.draw.polygon(screen, (30, 60, 90), int_pts)
            pygame.draw.lines(screen, COLOR_MIRROR, True, int_pts, 3)

        elif self.obj_type == "glass":
            # 반투명
            s = pygame.Surface((SCREEN_WIDTH, SCREEN_HEIGHT), pygame.SRCALPHA)  # 임시 서피스를 통해 반투명 렌더링
            pygame.draw.polygon(s, COLOR_GLASS, int_pts)
            screen.blit(s, (0, 0))  # 블릿 처리로 자연스럽게 표현
            pygame.draw.lines(screen, (100, 200, 160), True, int_pts, 2)

        elif self.obj_type == "slit":
            pygame.draw.polygon(screen, (60, 50, 30), int_pts)
            pygame.draw.lines(screen, COLOR_SLIT, True, int_pts, 2)
    
        else: # obstacle
            pygame.draw.polygon(screen, (40, 25, 25), int_pts)
            pygame.draw.lines(screen, COLOR_OBSTACLE, True, int_pts, 2)

        if is_selected: # 선택된 객체는 테두리가 더 강조됨
            pygame.draw.lines(screen, (255, 255, 255), True, int_pts, 2)


# ==========================================
# 3. 타겟 센서 클래스
# ==========================================
class TargetSensor:
    def __init__(self, x, y, radius=16):
        self.x = float(x)
        self.y = float(y)
        self.radius = radius    # 센서 반경
        self.is_hit = False

    def check_hit(self, p1, p2):
        """선분과 원(타겟)의 충돌 검사"""
        p = np.array([self.x, self.y])
        d = p2 - p1     # 선분 벡터
        seg_len_sq = np.dot(d, d)   # 선분 벡터 제곱
        if seg_len_sq == 0:
            return np.linalg.norm(p - p1) <= self.radius
        
        # 원 중심에서 선분 위로의 정사영 비율 t
        t = max(0.0, min(1.0, np.dot(p - p1, d) / seg_len_sq))  # 0 < t < 1 범위, t=0이면 p1, t=1이면 p2, 그 외는 선분 위의 점
        proj = p1 + t * d   # 선분 위에서 타겟 중심과 가장 가까운 점
        if np.linalg.norm(p - proj) <= self.radius:
            self.is_hit = True
            return True
        return False

    def draw(self, screen):
        color = COLOR_TARGET_HIT if self.is_hit else COLOR_TARGET   # 적중 시 밝은 노란색 / 미적중 시 초록색
        pos = (int(self.x), int(self.y))
        pygame.draw.circle(screen, color, pos, self.radius)
        pygame.draw.circle(screen, COLOR_WHITE, pos, self.radius, 2)
        pygame.draw.circle(screen, COLOR_BG, pos, 4) # 타겟 가운데 구멍 뚫기


# ==========================================
# 4. 광학 수학 연산 모듈 (Core Optics Engine)
# [Math_06, Math_07, Math_08]
# ==========================================
def line_ray_intersection(p_ray, d_ray, q1, q2):
    """
    선분과 광선의 교점 탐색
    2D 외적(Cross Product) 행렬식을 통한 고속 해법
    """
    edge = q2 - q1
    cross_d_e = d_ray[0] * edge[1] - d_ray[1] * edge[0]
    
    if abs(cross_d_e) < 1e-9: # 평행한 경우
        return None, None, None

    qp = q1 - p_ray
    t = (qp[0] * edge[1] - qp[1] * edge[0]) / cross_d_e
    u = (qp[0] * d_ray[1] - qp[1] * d_ray[0]) / cross_d_e

    # t > 1e-4: 셀프 인터섹션 방지 오프셋
    # 0 <= u <= 1: 교점이 다각형 변 선분 내부에 존재하는지 확인
    if t > 1e-4 and 0.0 <= u <= 1.0:
        hit_pos = p_ray + t * d_ray
        # 법선 벡터 계산 (-dy, dx)
        normal = np.array([-edge[1], edge[0]])
        normal = normal / np.linalg.norm(normal)
        return t, hit_pos, normal
    return None, None, None


def reflect_vector(d, normal):
    """
    반사: 벡터 내적 기반 반사 공식
    r = d - 2 * (d · n) * n
    """
    return d - 2.0 * np.dot(d, normal) * normal


def refract_vector(d, normal, n1=1.0, n2=1.5):
    """
    굴절: 벡터 형태의 스넬 법칙 (Snell's Law) / 임계각 입사각 비교
    전반사 발생 시 반사 벡터로 반환
    """
    cos_theta1 = -np.dot(d, normal)
    eta = n1 / n2 # 에타: 굴절률의 비율
    k = 1.0 - eta**2 * (1.0 - cos_theta1**2)
    
    if k < 0.0: # 전반사 조건 /  k >= 0.0 일 때는 정상 굴절
        return reflect_vector(d, normal), True
    
    refract_dir = eta * d + (eta * cos_theta1 - math.sqrt(k)) * normal
    refract_dir = refract_dir / np.linalg.norm(refract_dir)
    return refract_dir, False


# ==========================================
# 5. 재귀적 광선 추적기
# ==========================================
def trace_ray(screen, p_start, d_dir, objects, targets, depth=0, max_depth=10, intensity=1.0):
    if depth >= max_depth or intensity < 0.05:     # 최대 재귀 깊이(기본 10) 또는 광도 임계값(0.05) 도달 시 종료
        return

    closest_t = float('inf')
    closest_hit = None
    hit_normal = None
    hit_obj = None

    # 1. 모든 오브젝트의 모든 변에 대해 최단 거리 교점 탐색
    for obj in objects:
        for q1, q2 in obj.get_edges():
            t, hit_pos, normal = line_ray_intersection(p_start, d_dir, q1, q2)
            if t is not None and t < closest_t:
                closest_t = t
                closest_hit = hit_pos
                hit_normal = normal
                hit_obj = obj

    # 2. 충돌 여부에 따른 광선 끝점 결정
    if closest_hit is not None:
        p_end = closest_hit # 부딪힌 물체가 있으면 closest_hit까지
    else:
        p_end = p_start + d_dir * 1500.0 # 화면 끝까지 도달

    # 3. 레이저 선분 렌더링 (광도(0.5 기준)에 따른 굵기/색상)
    color = COLOR_LASER if intensity > 0.5 else COLOR_LASER_WEAK
    thickness = max(1, int(3 * intensity))
    pygame.draw.line(screen, color, (int(p_start[0]), int(p_start[1])), (int(p_end[0]), int(p_end[1])), thickness)

    # 4. 타겟 센서 충돌 검사
    for target in targets:
        target.check_hit(p_start, p_end)

    if closest_hit is None:
        return

    # 법선 벡터가 광선의 반대 방향을 향하도록 정렬
    # 반환한 법선은 다각형 변의 방향에 따라 광선과 같은 쪽을 향할 수도 있음.
    # 내적이 양수면 부호를 뒤집어 항상 광선이 날아오는 쪽을 향하게 맞춤.
    if np.dot(d_dir, hit_normal) > 0:
        hit_normal = -hit_normal


    # 5. 광학 상호작용 분기 (반사 / 굴절 / 회절)
    if hit_obj.obj_type == "mirror":
        # 반사
        r_dir = reflect_vector(d_dir, hit_normal)
        trace_ray(screen, closest_hit, r_dir, objects, targets, depth + 1, max_depth, intensity)

    elif hit_obj.obj_type == "glass":
        # 굴절: 공기(1.0) <-> 유리(1.5)
        # 방금 지나온 선분의 중점이 유리 내부면 탈출(1.5 -> 1.0), 외부면 입사(1.0 -> 1.5)
        mid = (p_start + closest_hit) * 0.5
        is_exiting = hit_obj.contains_point(mid[0], mid[1])

        n1 = hit_obj.refractive_index if is_exiting else 1.0
        n2 = 1.0 if is_exiting else hit_obj.refractive_index

        t_dir, is_tir = refract_vector(d_dir, hit_normal, n1, n2)
        # 굴절 시 약 15% 광도 감쇄
        trace_ray(screen, closest_hit, t_dir, objects, targets, depth + 1, max_depth, intensity * 0.85)

    elif hit_obj.obj_type == "slit":
        # 회절: 슬릿 중심 통과 시 3갈래 부채꼴
        base_angle = math.atan2(d_dir[1], d_dir[0])
        diffraction_angles = [-math.radians(18), 0.0, math.radians(18)] # 분기 각도
        intensities = [0.4, 0.8, 0.4] # 중심 회절 강도 분포

        for d_angle, intens in zip(diffraction_angles, intensities):
            ang = base_angle + d_angle
            spread_dir = np.array([math.cos(ang), math.sin(ang)])
            trace_ray(screen, closest_hit + spread_dir * 1.0, spread_dir, objects, targets, depth + 1, max_depth, intensity * intens)

    elif hit_obj.obj_type == "obstacle":
        # 흡수 / 차단, 광선 진행 중단
        pygame.draw.circle(screen, (255, 100, 100), (int(closest_hit[0]), int(closest_hit[1])), 3)


# ==========================================
# 6. 스테이지 구성 모듈 (Levels)
# ==========================================
def load_stage(stage_num):
    objects = []
    targets = []
    
    # 공통: 레이저 발사대 위치 및 방향
    laser_emitter = (np.array([80.0, 350.0]), np.array([1.0, 0.0]))

    if stage_num == 1:
        # [Stage 1: 반사 퍼즐 (Reflection)]
        # 거울 2개를 회전시켜 장애물을 피해 타겟에 도달
        objects.append(PolygonModel([(-10, -60), (10, -60), (10, 60), (-10, 60)], 350, 350, math.radians(45), "mirror"))
        objects.append(PolygonModel([(-10, -60), (10, -60), (10, 60), (-10, 60)], 650, 150, math.radians(-45), "mirror"))
        objects.append(PolygonModel([(-20, -100), (20, -100), (20, 100), (-20, 100)], 500, 350, 0, "obstacle", False))
        targets.append(TargetSensor(650, 550))

    elif stage_num == 2:
        # [Stage 2: 굴절 퍼즐 (Refraction)]
        # 유리 프리즘을 통과할 때 꺾이는 굴절각을 이용해 좁은 틈 통과
        objects.append(PolygonModel([(-40, -70), (40, -70), (40, 70), (-40, 70)], 300, 350, math.radians(25), "glass"))
        objects.append(PolygonModel([(-10, -50), (10, -50), (10, 50), (-10, 50)], 600, 480, math.radians(-30), "mirror"))
        objects.append(PolygonModel([(-15, -120), (15, -120), (15, 120), (-15, 120)], 480, 250, 0, "obstacle", False))
        objects.append(PolygonModel([(-15, -120), (15, -120), (15, 120), (-15, 120)], 480, 580, 0, "obstacle", False))
        targets.append(TargetSensor(850, 480))

    elif stage_num == 3:
        # [Stage 3: 회절 퍼즐 (Diffraction)]
        # 회절 슬릿을 통과시켜 1개의 레이저를 2갈래로 분기, 2개 타겟 동시 적중
        objects.append(PolygonModel([(-8, -40), (8, -40), (8, 40), (-8, 40)], 320, 350, 0, "slit"))
        objects.append(PolygonModel([(-10, -50), (10, -50), (10, 50), (-10, 50)], 600, 220, math.radians(-35), "mirror"))
        objects.append(PolygonModel([(-10, -50), (10, -50), (10, 50), (-10, 50)], 600, 480, math.radians(35), "mirror"))
        targets.append(TargetSensor(820, 220))
        targets.append(TargetSensor(820, 480))

    return laser_emitter, objects, targets


# ==========================================
# 7. 메인 실행 루프
# ==========================================
def main():
    pygame.init()
    screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
    pygame.display.set_caption("PrismRay: 2D Optical Physics Engine (Reflection/Refraction/Diffraction)")
    clock = pygame.time.Clock()
    font_large = pygame.font.SysFont("arial", 28, bold=True)
    font_small = pygame.font.SysFont("arial", 16)

    current_stage = 1
    total_stages = 3
    laser_emitter, objects, targets = load_stage(current_stage)

    selected_obj = None
    is_dragging = False
    drag_offset_x = 0
    drag_offset_y = 0

    running = True
    while running:
        clock.tick(FPS)
        mx, my = pygame.mouse.get_pos()

        # ----------------------------------------------------
        # 1. 이벤트 처리
        # ----------------------------------------------------
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

            # 마우스 좌클릭: 오브젝트 선택 및 드래그
            elif event.type == pygame.MOUSEBUTTONDOWN:
                if event.button == 1: # 좌클릭
                    clicked_any = False
                    for obj in reversed(objects): # 위쪽에 있는 오브젝트 우선 선택
                        if obj.is_movable and obj.contains_point(mx, my):
                            selected_obj = obj
                            is_dragging = True
                            drag_offset_x = obj.x - mx
                            drag_offset_y = obj.y - my
                            clicked_any = True
                            break
                    # 빈 화면을 클릭한 경우 선택 해제
                    if not clicked_any:
                        is_dragging = False

            # 마우스 클릭 해제: 드래그 종료 (선택 상태는 Q/E 회전을 위해 유지)
            elif event.type == pygame.MOUSEBUTTONUP:
                if event.button == 1:
                    is_dragging = False

            # 키보드
            elif event.type == pygame.KEYDOWN:
                # Q/E 키 회전
                if selected_obj:
                    if event.key == pygame.K_q:
                        selected_obj.rotation += math.radians(5) # Q키 반시계 방향 5도
                    elif event.key == pygame.K_e:
                        selected_obj.rotation -= math.radians(5) # E키 시계 방향 5도

                # 스테이지 재시작 및 이동
                if event.key == pygame.K_r:
                    laser_emitter, objects, targets = load_stage(current_stage)
                    selected_obj = None
                elif event.key == pygame.K_1:
                    current_stage = 1
                    laser_emitter, objects, targets = load_stage(current_stage)
                    selected_obj = None
                elif event.key == pygame.K_2:
                    current_stage = 2
                    laser_emitter, objects, targets = load_stage(current_stage)
                    selected_obj = None
                elif event.key == pygame.K_3:
                    current_stage = 3
                    laser_emitter, objects, targets = load_stage(current_stage)
                    selected_obj = None

        # Q, E키를 꾹 누르고 있을 때 연속 회전
        keys = pygame.key.get_pressed()
        if selected_obj:
            if keys[pygame.K_q]:
                selected_obj.rotation += math.radians(2)
            if keys[pygame.K_e]:
                selected_obj.rotation -= math.radians(2)

        # 드래그 중 위치 이동
        if is_dragging and selected_obj:
            selected_obj.x = mx + drag_offset_x
            selected_obj.y = my + drag_offset_y

        # ----------------------------------------------------
        # 2. 게임 상태 갱신
        # ----------------------------------------------------
        for target in targets:
            target.is_hit = False

        # ----------------------------------------------------
        # 3. 렌더링
        # ----------------------------------------------------
        screen.fill(COLOR_BG)

        # 3-1. 광학 오브젝트 및 타겟 렌더링
        for obj in objects:
            obj.draw(screen, is_selected=(obj == selected_obj))
        for target in targets:
            target.draw(screen)


        # 3-2. 레이저 발사대 표시 및 광선 추적 실행
        p_emit, d_emit = laser_emitter
        pygame.draw.circle(screen, (255, 200, 50), (int(p_emit[0]), int(p_emit[1])), 8)
        trace_ray(screen, p_emit, d_emit, objects, targets)


        # 3-3. UI 정보 출력
        title_text = font_large.render(f"STAGE {current_stage} / {total_stages}", True, COLOR_WHITE)
        screen.blit(title_text, (25, 20))

        stage_desc = {
            1: "Reflection: Rotate & Move Mirrors to guide the laser",
            2: "Refraction: Pass through Glass Prism (Snell's Law) & avoid blockers",
            3: "Diffraction: Pass Slit to split beam into 3 rays and hit both targets"
        }
        desc_text = font_small.render(stage_desc[current_stage], True, (180, 190, 205))
        screen.blit(desc_text, (25, 60))

        help_text = font_small.render("[Mouse Drag: Move]  [Q / E: Rotate]  [R: Reset]  [1,2,3: Jump Stage]", True, COLOR_GRAY)
        screen.blit(help_text, (25, SCREEN_HEIGHT - 35))


        # 모든 타겟 적중 시 클리어
        all_cleared = all(t.is_hit for t in targets)
        if all_cleared:
            clear_text = font_large.render("STAGE CLEARED!", True, (50, 255, 120))
            screen.blit(clear_text, (SCREEN_WIDTH - 260, 25))

        pygame.display.flip()

    pygame.quit()
    sys.exit()

if __name__ == "__main__":
    main()