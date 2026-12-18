# T6. Dish locations

* `onehot` excites eight inputs in successive windows. Check the dish
  coordinates up to a common origin and the location and amplitude of
  each N2 autocorrelation. Only that input's autocorrelation can be
  nonzero during its window. The opposite BB polarization must vanish.
  At every frequency and beam the steering phase must be within 5° of
  −2π s ν_c n_b·r_d/c and the amplitude ratio within 10%.
* `pairs` excites six dish pairs at distinct frequencies. Unit PFB gains
  avoid saturation. Unit FRB1 weights keep the two-dish fringes above
  half-precision underflow on CHIME. For output factors 16, 32 and 64
  where present, compare the whole normalized fringe to
  (1 + cos π(p Δm/M + q Δn/N))/2 within 0.01. Check the peak set where
  adjacent levels can be resolved.
* `half` masks the northern half of the array, checks that the missing
  inputs are silent and repeats T2 on an FRB2 beam with only the present
  dishes. CHIME lists missing feeds explicitly in beamformer order.
