#include "gnssNavSymbols.hpp"

#include <algorithm> // for clamp
#include <cmath>     // for log10, sqrt, arg, polar, remainder, abs

namespace gnss {

// Weight of each new symbol in the running means of the residual angle and the SNR, and of each
// record in those of the prompts' power: ~1 s.
static constexpr double EMA_W = 0.01;
static constexpr double EMA_W_REC = 0.001;
// Without a pilot: weight of each period in the frequency estimate (~100 periods), and the pairs
// of each parity seen before the symbols' pairing is chosen.
static constexpr double EMA_W_FLL = 0.01;
static constexpr long long PARITY_MIN = 25;

NavSymbolTrack::NavSymbolTrack(int symbol_records, int periods_per_symbol, long long rec_samples,
                               double rec_dt, bool pilot, double offset_rad, size_t keep,
                               bool short_ok, bool exact_edges, int pair_hold) :
    _period_records(symbol_records / periods_per_symbol), _periods_per_symbol(periods_per_symbol),
    _rec_samples(rec_samples), _rec_dt(rec_dt), _pilot(pilot), _short_ok(short_ok),
    _exact(exact_edges), _pair_hold(pair_hold), _unturn(std::polar(1.0, -offset_rad)), _keep(keep) {
}

// The code phase at sample @p seq mod @p chips, by the generators' C(n) = arg + n * cps
// (ChannelizedReplicaBank::window_advance_chips, the same cps), in long double: n is ~1e14
// samples. @p cps returns the chips per sample.
static long double phase_at(double cp_arg, double doppler_hz, long long seq, double chip_rate,
                            double sample_rate, double carrier_hz, double code_doppler_sign,
                            double chips, double& cps) {
    cps = chip_rate / sample_rate * (1.0 + code_doppler_sign * doppler_hz / carrier_hz);
    const long double L = (long double)chips;
    const long double adv = (long double)seq * (long double)cps;
    long double ph = std::fmod((long double)cp_arg + adv - std::floor(adv / L) * L, L);
    if (ph < 0.0L)
        ph += L;
    return ph;
}

double symbol_edge_frac(double cp_arg, double doppler_hz, long long seq, long long rec_samples,
                        double chip_rate, double sample_rate, double carrier_hz,
                        double code_doppler_sign, double symbol_chips) {
    double cps;
    const long double ph = phase_at(cp_arg, doppler_hz, seq, chip_rate, sample_rate, carrier_hz,
                                    code_doppler_sign, symbol_chips, cps);
    const double span = (double)rec_samples * cps;
    const double to_edge = (double)((long double)symbol_chips - ph);
    return to_edge < span ? to_edge / span : 1.0;
}

double period_edge_frac(double cp_arg, double doppler_hz, long long seq, long long rec_samples,
                        double chip_rate, double sample_rate, double carrier_hz,
                        double code_doppler_sign, double period_chips, double lead) {
    double cps;
    const long double ph = phase_at(cp_arg, doppler_hz, seq, chip_rate, sample_rate, carrier_hz,
                                    code_doppler_sign, period_chips, cps);
    const double span = (double)rec_samples * cps;
    // ph chips since the boundary at or before the record's start.
    if ((double)ph <= lead * span)
        return -(double)ph / span;
    const double to_edge = (double)((long double)period_chips - ph);
    return to_edge < span ? to_edge / span : 1.0;
}

void NavSymbolTrack::reset(End why) {
    _next_seq = -1;
    n_records = 0;
    n_boundary = 0;
    _pow_data = 0.0;
    _pow_pilot = 0.0;
    _n_axis = 0;
    _fll = {};
    _have_sq = false;
    _phase = 0.0;
    carrier_hz = 0.0;
    restart(why);
}

bool NavSymbolTrack::end_if_lost(double min_snr_db) {
    if (n_sym == 0)
        return false;
    if (snr_db() >= min_snr_db) {
        _snr_reached = true;
        return false;
    }
    if (!_snr_reached)
        return false;
    restart(END_LOST);
    return true;
}

void NavSymbolTrack::restart(End why) {
    _snr_reached = false;
    if (n_sym > 0) {
        ++n_restart;
        ++n_end[why];
    }
    n_sym = 0;
    sym.clear();
    soft.clear();
    llr.clear();
    _in_period = false;
    _cur_records = 0;
    _ended.clear();
    _n_period = 0;
    _have_last = false;
    _pair_e[0] = _pair_e[1] = 0.0;
    _pair_n[0] = _pair_n[1] = 0;
    _parity = -1;
    _pair_lead = 0;
    _lead_parity = -1;
    _have_th = false;
}

void NavSymbolTrack::push(const Rec& r) {
    if (_next_seq >= 0 && r.seq != _next_seq)
        restart(END_GAP);
    _next_seq = r.seq + _rec_samples;
    ++n_records;
    _pow_data += EMA_W_REC * (std::norm(r.data) - _pow_data);
    _pow_pilot += EMA_W_REC * (std::norm(r.pilot) - _pow_pilot);

    // With exact_edges, the period's length in records from its boundaries' places.
    const double len = (double)(r.seq - _cur_seq) / (double)_rec_samples + r.head_frac - _cur_frac;
    if (r.head_frac >= 1.0 || (_exact && _in_period && std::abs(len) < PERIOD_TOL)) {
        // No boundary, or with exact_edges the one _cur started at, placed again by this
        // record's model: the whole record is in the current period.
        if (_in_period) {
            _cur.data += r.data;
            _cur.pilot += r.pilot;
            ++_cur_records;
        }
        return;
    }
    ++n_boundary;
    // A boundary: the head ends the current period and the tail starts the next. The pilot,
    // which has no head of its own, is split between them by the head's share of the record,
    // so each period's reference covers the same time as its data.
    //
    // With exact_edges the head is the tracker's: split at the first boundary past its first
    // hop's last sample (GnssCudaDespread's m_head_for), which need not be the one head_frac
    // places. A record without a split whose boundary is near its start, or before it, is all
    // the next period's; and with one-record periods a split well after head_frac's boundary is
    // at the record's next one (head_frac's is before the record or in its first hop).
    std::complex<double> head = r.head;
    if (_exact
        && (r.split_frac >= 1.0 ? r.head_frac < 0.5
                                : _period_records == 1 && r.split_frac - r.head_frac > 0.5))
        head = 0.0;
    const double share = std::clamp(r.head_frac, 0.0, 1.0);
    if (_in_period) {
        double cur_len = _exact ? len : (double)(_cur_records + 1);
        if (_exact && _period_records == 1 && std::abs(len - 2.0) <= PERIOD_TOL) {
            // With one-record periods the boundary just before this record can be placed by
            // neither record: the last one's model placed the boundary before that (PERIOD_LEAD
            // before its own start), and this one's model puts it past PERIOD_LEAD and places
            // its own. It ends the current period, which holds the last record.
            cur_len = 0.5 * len;
            ++n_boundary;
            end_period(_cur, cur_len);
            _cur = {std::complex<double>(), std::complex<double>(),
                    r.utc + (r.head_frac - cur_len) * _rec_dt};
        }
        _cur.data += head;
        _cur.pilot += share * r.pilot;
        end_period(_cur, cur_len);
    }
    _in_period = true;
    _cur = {r.data - head, (1.0 - share) * r.pilot, r.utc + r.head_frac * _rec_dt};
    _cur_records = 0;
    _cur_seq = r.seq;
    _cur_frac = r.head_frac;
}

void NavSymbolTrack::end_period(const Sym& s, double len) {
    // A period spans its records, plus one when its ends split records. Any other length means
    // a boundary was missed or doubled, and the count is lost. With exact_edges @p len is the
    // period's length in records, off its nominal one only where the code model jumped.
    const bool ok =
        _exact ? std::abs(len - _period_records) <= PERIOD_TOL
               : len >= _period_records - (_short_ok ? 1 : 0) && len <= _period_records + 1;
    if (!ok) {
        restart(END_PERIOD);
        return;
    }
    if (_pilot) {
        end_symbol(s);
        return;
    }
    // Without a pilot the carrier left over turns the symbols: a frequency-locked loop on the
    // squared periods, which the data sign does not reach, measures it, and each period is
    // turned back before the periods pair into symbols.
    const std::complex<double> sq = s.data * s.data;
    if (_have_sq) {
        const std::complex<double> d = sq * std::conj(_last_sq);
        const double a = std::abs(d);
        if (a > 0.0)
            _fll += EMA_W_FLL * (d / a - _fll);
    }
    _last_sq = sq;
    _have_sq = true;
    const double step = 0.5 * std::arg(_fll); // radians per period
    _phase = std::remainder(_phase + step, 2.0 * M_PI);
    carrier_hz = step / (2.0 * M_PI * _period_records * _rec_dt);
    Sym p = s;
    p.data *= std::polar(1.0, -_phase);
    ++_n_period;
    if (_periods_per_symbol == 1) {
        end_symbol(p);
        return;
    }
    // Two periods to a symbol, paired the way that gives the larger symbols: the sign changes
    // only between symbols, so the other pairing sums across half of its changes. Where the
    // message holds one sign for a while, both ways give the same, so a way is taken only once
    // it has led by PAIR_MARGIN for PAIR_CHOOSE periods in a row, and the one in use is given up
    // only once the other has led for _pair_hold.
    if (_have_last) {
        const std::complex<double> z = _last.data + p.data;
        const int q = (int)((_n_period - 1) & 1); // parity of the pair's first period
        _pair_e[q] += EMA_W * (std::norm(z) - _pair_e[q]);
        ++_pair_n[q];
        if (_pair_n[0] >= PARITY_MIN && _pair_n[1] >= PARITY_MIN) {
            const int lead = _pair_e[1] > _pair_e[0] ? 1 : 0;
            const bool ahead = _pair_e[lead] > (1.0 + PAIR_MARGIN) * _pair_e[1 - lead];
            int best = _parity;
            if (_pair_hold <= 0) {
                best = lead;
            } else if (ahead && lead != _parity) {
                if (lead != _lead_parity) {
                    _lead_parity = lead;
                    _pair_lead = 0;
                }
                if (++_pair_lead >= (_parity < 0 ? PAIR_CHOOSE : _pair_hold))
                    best = lead;
            } else if (_pair_lead > 0) {
                if (_parity >= 0)
                    ++n_pair_kept;
                _pair_lead = 0;
            }
            if (_parity >= 0 && best != _parity) {
                // The decisions so far were paired wrongly: start the stream again on the right
                // pairing, keeping what was learnt about it.
                const double e[2] = {_pair_e[0], _pair_e[1]};
                const long long n[2] = {_pair_n[0], _pair_n[1]};
                const long long np = _n_period;
                restart(END_PAIRING);
                _pair_e[0] = e[0];
                _pair_e[1] = e[1];
                _pair_n[0] = n[0];
                _pair_n[1] = n[1];
                _n_period = np;
            }
            if (best != _parity)
                _pair_lead = 0;
            _parity = best;
            if (_parity >= 0 && q == _parity)
                end_symbol({z, {}, _last.t_start});
        }
    }
    _last = p;
    _have_last = true;
}

void NavSymbolTrack::end_symbol(const Sym& s) {
    if (_ended.size() == 2) {
        // Decide the newest ended symbol against a reference centred on it.
        const Sym& k = _ended.back();
        if (_pilot) {
            const std::complex<double> ref = _ended.front().pilot + k.pilot + s.pilot;
            const double ref_amp = std::abs(ref);
            if (ref_amp > 0.0) {
                const std::complex<double> y = k.data * std::conj(ref) * _unturn / ref_amp;
                const double y_amp = std::abs(y);
                if (y_amp > 0.0) {
                    const std::complex<double> u = y / y_amp;
                    _sq += EMA_W * (u * u - _sq);
                }
                residual_rad = 0.5 * std::arg(_sq);
                // In units of the pilot's amplitude over one symbol; the reference sums three.
                const std::complex<double> yr = y * std::polar(1.0, -residual_rad);
                decide(k.t_start, yr.real(), 3.0 * yr.real() / ref_amp, yr);
            }
        } else {
            // The data's own phase from the three squared symbols, kept continuous across the
            // squaring's half-turn ambiguity, so only the stream's overall sign is open.
            const std::complex<double> f = _ended.front().data, c = s.data;
            const std::complex<double> S = f * f + k.data * k.data + c * c;
            const double amp = std::sqrt(std::abs(S) / 3.0);
            if (amp > 0.0) {
                const double th = 0.5 * std::arg(S);
                _th = _have_th ? _th + std::remainder(th - _th, M_PI) : th;
                _have_th = true;
                const double proj = std::real(k.data * std::polar(1.0, -_th));
                // For its noise, the symbol on the axis of its neighbours alone: the decision's
                // axis leans toward the symbol's own noise.
                decide(k.t_start, proj, proj / amp,
                       k.data * std::polar(1.0, -0.5 * std::arg(f * f + c * c)));
            }
        }
    }
    _ended.push_back(s);
    if (_ended.size() > 2)
        _ended.pop_front();
}

void NavSymbolTrack::decide(double t_start, double proj, double v, std::complex<double> ax) {
    if (n_sym == 0)
        t0 = t_start;
    t_last = t_start;
    // The power along the axis and across it, as plain means until they reach EMA_W's span.
    const double w = std::max(EMA_W, 1.0 / (double)++_n_axis);
    _pp += w * (ax.real() * ax.real() - _pp);
    _qq += w * (ax.imag() * ax.imag() - _qq);
    // A^2 less two standard errors of pp - qq, whose variance is ~2 w pp qq on Gaussian noise,
    // so that noise alone seldom shows an amplitude.
    const double a2 = _pp - _qq - 2.0 * std::sqrt(2.0 * w * _pp * _qq);
    sym.push_back(proj >= 0.0 ? 1 : -1);
    soft.push_back((float)v);
    llr.push_back(a2 > 0.0 && _qq > 0.0 ? (float)(2.0 * std::sqrt(a2) * std::abs(proj) / _qq)
                                        : 0.0f);
    ++n_sym;
    while (sym.size() > _keep) {
        sym.pop_front();
        soft.pop_front();
        llr.pop_front();
    }
    _m1 += EMA_W * (std::abs(v) - _m1);
    _m2 += EMA_W * (v * v - _m2);
}

double NavSymbolTrack::data_pilot_db() const {
    if (!(_pow_data > 0.0) || !(_pow_pilot > 0.0))
        return 0.0;
    return 10.0 * std::log10(_pow_data / _pow_pilot);
}

double NavSymbolTrack::snr_db() const {
    const double var = _m2 - _m1 * _m1;
    if (!(var > 0.0) || !(_m1 > 0.0))
        return 0.0;
    return 10.0 * std::log10(_m1 * _m1 / var);
}

} // namespace gnss
