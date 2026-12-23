import win32com.client


class OpticalPerformanceAnalyzer:
    """CODE V, RSoft, LightTools 기반 MTF/PSF 통합 분석 클래스"""

    def __init__(self):
        self.cv = None     # CODE V
        self.rsoft = None  # RSoft
        self.lt = None     # LightTools

    def connect_software(self):
        try:
            self.cv = win32com.client.Dispatch("CodeV.Application")
            # self.rsoft = win32com.client.Dispatch("RSoft.CAD")  # 필요 시 활성화
            self.lt = win32com.client.Dispatch("LightTools.LTAPI4")
            print("Software connection successful.")
        except Exception as e:
            print(f"Connection Error: {e}")

    def run_codev_analysis(self, lens_file_abs_path):
        """CODE V에서 렌즈 로드 후 기본 PSF 및 MTF 계산"""
        if not self.cv:
            return

        self.cv.Command(f"RES {lens_file_abs_path}")

        print("Calculating PSF in CODE V...")
        self.cv.Command("PSF; GO")

        print("Calculating MTF in CODE V...")
        self.cv.Command("MTF; GO")

    def integrate_rsoft_data(self, surface_path, rsoft_bsdf_file):
        """RSoft에서 계산된 회절/산란 데이터를 LightTools 표면 속성(UDOP)으로 매핑"""
        if not self.lt:
            return
        print(f"Applying RSoft data: {rsoft_bsdf_file} -> {surface_path}")
        # self.lt.DbSet(surface_path, "OpticalProperty", rsoft_bsdf_file)

    def run_lighttools_psf(self):
        """LightTools에서 시스템 전체 광선 추적 및 Receiver 기반 PSF/MTF 분석"""
        if not self.lt:
            return

        print("Analyzing System Performance in LightTools...")
        self.lt.Cmd("BeginSimulation")
        # GetChartData API 등을 활용하여 Receiver의 그리드 데이터를 배열로 추출


if __name__ == "__main__":
    analyzer = OpticalPerformanceAnalyzer()
    analyzer.connect_software()
    analyzer.run_codev_analysis(r"C:\Optical_Project\my_lens_design.seq")
    # analyzer.integrate_rsoft_data("LensSurface_1", r"C:\Optical_Project\grating.bsdf")
    analyzer.run_lighttools_psf()
