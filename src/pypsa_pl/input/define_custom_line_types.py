DEFAULT_LINE_TYPE = "3x468/24-A1F/UHST-261"
DEFAULT_VOLTAGES = {"electricity EHV": 400.0}  # kV


def add_custom_line_types(network):
    network.line_types.add(
        "3x468/24-A1F/UHST-261",
        f_nom=50.0,  # Hz
        r_per_length=0.022,  # Ω/km
        x_per_length=0.28,  # Ω/km
        c_per_length=13,  # nF/km
        i_nom=2.81458,  # kA; equiv. to 1950 MVA per 400 kV circuit
        mounting="ol",  # ol = overhead line, cs = underground cable
        cross_section=468,  # mm²
        references="PSE-SF.Linia 400kV.0 PL/2024v1 & JAO Static Grid Model v6",
        overwrite=True,
    )
