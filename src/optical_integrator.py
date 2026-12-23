import win32com.client


class OpticalSystemIntegrator:
    """CODE V, RSoft, LightTools COM 연동 통합 프레임워크"""

    def __init__(self):
        self.codev = None
        self.rsoft = None
        self.lt = None

    def connect_codev(self):
        """CODE V 연결 (기하 광학 설계)"""
        try:
            self.codev = win32com.client.Dispatch("CodeV.Application")
            print("Successfully connected to CODE V")
        except Exception as e:
            print(f"CODE V Connection Error: {e}")

    def connect_rsoft(self):
        """RSoft CAD 연결 (나노/회절 광학 설계)"""
        try:
            self.rsoft = win32com.client.Dispatch("RSoft.CAD")
            print("Successfully connected to RSoft")
        except Exception as e:
            print(f"RSoft Connection Error: {e}")

    def connect_lighttools(self):
        """LightTools 연결 (조명 및 시스템 해석)"""
        try:
            self.lt = win32com.client.Dispatch("LightTools.LTAPI4")
            print("Successfully connected to LightTools")
        except Exception as e:
            print(f"LightTools Connection Error: {e}")

    def run_workflow(self, lens_seq_path="CV_LENS_FILE.seq"):
        # 1. CODE V: 렌즈 데이터 최적화 및 파라미터 추출
        if self.codev:
            self.codev.Command(f"RES {lens_seq_path}")

        # 2. RSoft: 미세 구조(Diffractive element 등) 계산
        if self.rsoft:
            pass

        # 3. LightTools: 최종 시스템 성능 평가 (Ghosting, Stray light 등)
        if self.lt:
            self.lt.Cmd("View; Update")
            print("Workflow completed in LightTools")


if __name__ == "__main__":
    integrator = OpticalSystemIntegrator()
    integrator.connect_codev()
    integrator.connect_rsoft()
    integrator.connect_lighttools()
    integrator.run_workflow()
