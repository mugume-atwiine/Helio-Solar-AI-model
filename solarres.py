"""Solar resource calculations following Chapter 2: Solar Resource (Dr F. Mujjuni, MEC4105).

Method, slide by slide:
  Declination   delta = 23.45 sin(360/365 (DoY + 284))                  [slide 29]
  Equation of time  E = 9.87 sin2B - 7.53 cosB - 1.5 sinB,
                    B = 360 (DoY - 81)/364                              [slide 28]
  Solar time    ST = standard time + E + 4(lon - 15 TZ)                 [slide 28]
  Hour angle    omega = 15 (ST - 12)                                    [slide 29]
  Elevation     sin h = sin d sin phi + cos d cos phi cos omega         [slide 29]
  Eccentricity  E0 by Spencer's Fourier series, Gamma = 360(DoY-1)/365  [slide 40]
  G_ET,h        = E0 * 1367 * sin h                                     [slide 40]
  Clearness     kT = Gh / G_ET,h                                        [slide 39]
  Erbs          Gb,h = Gh (1 - Psi)  ;  Gd,h = Gh - Gb,h                [slides 39-40]
  Liu & Jordan  Gb,i = Gb,h cos(theta)/sin h ; Gd,i = 0.5 Gd,h (1+cos a)[slide 41]
  Incidence     cos theta, full form                                    [slide 42]

Azimuth convention (slide 27): zero faces the equator - South in the northern
hemisphere, North in the southern. Angles toward the East are negative.
"""
import numpy as np

I0 = 1367.0                 # solar constant, W/m2  [slide 13]
SIN_H_FLOOR = np.sin(np.radians(5.0))   # avoid the 1/sin h blow-up at sunrise/sunset


def declination(doy):
    return np.radians(23.45*np.sin(np.radians(360.0/365.0*(doy + 284))))


def equation_of_time(doy):
    B = np.radians(360.0*(doy - 81)/364.0)
    return 9.87*np.sin(2*B) - 7.53*np.cos(B) - 1.5*np.sin(B)      # minutes


def eccentricity(doy):
    G = np.radians(360.0*(doy - 1)/365.0)
    return (1.0001 + 0.034221*np.cos(G) + 0.00128*np.sin(G)
            + 0.000719*np.cos(2*G) + 0.000077*np.sin(2*G))


def sun_position(doy, clock_hour, lat, lon, tz):
    """Returns solar elevation h (rad), declination (rad), hour angle (rad)."""
    st = clock_hour + (equation_of_time(doy) + 4.0*(lon - 15.0*tz))/60.0
    omega = np.radians(15.0*(st - 12.0))
    dec = declination(doy)
    phi = np.radians(lat)
    sin_h = np.clip(np.sin(dec)*np.sin(phi) + np.cos(dec)*np.cos(phi)*np.cos(omega), -1, 1)
    return np.arcsin(sin_h), dec, omega


def erbs_psi(kt):
    """Diffuse fraction Psi from the clearness index [slide 39]."""
    kt = np.clip(kt, 0.0, 1.0)
    mid = 0.9511 - 0.1604*kt + 4.388*kt**2 - 16.638*kt**3 + 12.336*kt**4
    return np.clip(np.where(kt <= 0.22, 1 - 0.09*kt,
                            np.where(kt < 0.8, mid, 0.165)), 0.0, 1.0)


def cos_incidence(dec, phi, slope, azim, omega):
    """cos(theta) between beam and collector normal [slide 42]. All radians."""
    return (np.sin(dec)*np.sin(phi)*np.cos(slope)
            - np.sin(dec)*np.cos(phi)*np.sin(slope)*np.cos(azim)
            + np.cos(dec)*np.cos(phi)*np.cos(slope)*np.cos(omega)
            + np.cos(dec)*np.sin(phi)*np.sin(slope)*np.cos(azim)*np.cos(omega)
            + np.cos(dec)*np.sin(slope)*np.sin(omega)*np.sin(azim))


def in_plane(ghi, doy, clock_hour, lat, lon, tz, slope_deg, azim_deg):
    """Full chain: GHI -> clearness -> Erbs split -> Liu & Jordan tilt.
    Returns dict with kt, Gbh, Gdh, Gbi, Gdi, Gi (all W/m2)."""
    h, dec, omega = sun_position(doy, clock_hour, lat, lon, tz)
    sin_h = np.sin(h)
    geth = eccentricity(doy)*I0*np.maximum(sin_h, 0.0)

    kt = np.where(geth > 1.0, ghi/np.maximum(geth, 1e-9), 0.0)
    psi = erbs_psi(kt)
    gbh = ghi*(1.0 - psi)
    gdh = ghi - gbh

    slope, azim, phi = np.radians(slope_deg), np.radians(azim_deg), np.radians(lat)
    cost = np.clip(cos_incidence(dec, phi, slope, azim, omega), 0.0, 1.0)
    gbi = np.where(sin_h > SIN_H_FLOOR, gbh*cost/np.maximum(sin_h, SIN_H_FLOOR), 0.0)
    gdi = 0.5*gdh*(1.0 + np.cos(slope))
    return dict(h=np.degrees(h), kt=kt, psi=psi, Gbh=gbh, Gdh=gdh,
                Gbi=gbi, Gdi=gdi, Gi=gbi + gdi, cos_theta=cost)
