#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <vector>

#include <VSHelper4.h>

#include "Common.h"
#include "DepanShared.h"


#define MIRROR_TOP 1
#define MIRROR_BOTTOM 2
#define MIRROR_LEFT 4
#define MIRROR_RIGHT 8


// Reflected/mirrored source columns can fall outside [0, row_size) for very
// large pans (the motion comes from the data clip and is never clamped to the
// frame size), so they are clamped via std::clamp(col, 0, row_size - 1) before
// indexing to avoid out-of-bounds reads.


// The translation reaching these kernels can be arbitrarily large. DepanStabilise's inertial
// smoother is only checked for finiteness, and InertialLimit's "soft limit" is a geometric mean
// (sqrt(dxdif * dxmax)) which does not bound magnitude -- a dxc of -2.5e16 has been observed in a
// crash dump. (int)floorf() of such a value yields INT_MIN, and the translation-only fast paths
// derive their loop spans as `1 - inttr0`, `row_size - 2 - inttr0` and `-inttr0`, all of which then
// overflow (signed overflow is UB, so the compiler is free to assume it cannot happen). The spans
// stop bounding the loop and it reads ~2GB outside the plane.
//
// Clamping the shift to one frame's worth keeps every float->int cast in range. Any shift at or
// past this limit already lands entirely outside the plane, so it produces the same border/mirror
// output it did before -- output for sane transforms is bit-identical.
static inline float ClampPlaneShift(float v, float lim) noexcept {
    if (std::isnan(v)) // std::clamp would pass NaN straight through
        return 0.0f;
    return std::clamp(v, -lim, lim);
}

static inline transform ClampTransformShift(const transform &tr, int row_size, int height) noexcept {
    const float lim = (float)(row_size + height + 64);
    transform t = tr;
    t.dxc = ClampPlaneShift(t.dxc, lim);
    t.dyc = ClampPlaneShift(t.dyc, lim);
    return t;
}


// Mirrored border pixel with blur: the average of the blurlen pixels of the row starting at column first (columns
// clamped to the row).
template <typename PixelType>
static inline PixelType BlurredMirror(const PixelType *row, int first, int blurlen, int row_size) noexcept {
    std::conditional_t<std::is_integral_v<PixelType>, int64_t, float> sum = 0;
    for (int i = first; i < first + blurlen; i++)
        sum += row[std::clamp(i, 0, row_size - 1)];
    return static_cast<PixelType>(sum / blurlen);
}

// The bicubic kernel's plain bilinear fallback next to the edges is computed in double: integer pixels are truncated
// and clamped, float pixels are stored as they are.
template <typename PixelType>
static inline PixelType TruncatedPixel(double v, int pixel_max) noexcept {
    if constexpr (std::is_integral_v<PixelType>)
        return static_cast<PixelType>(std::clamp(static_cast<int>(v), 0, pixel_max));
    else
        return static_cast<PixelType>(v);
}

// 4x4 bicubic interpolation around s[0] (columns -1..2, rows -1..2) with the 1D weights cx and cy, each scaled by 2048
// and summing to exactly 2048. Integer pixels are scaled back by 2^22 after adding roundBias; float pixels divide.
template <int roundBias, typename PixelType>
static inline auto Bicubic4x4(const PixelType *s, ptrdiff_t pitch, const int *cx, const int *cy) noexcept {
    using Acc = std::conditional_t<std::is_integral_v<PixelType>, int64_t, float>;
    s -= pitch + 1;
    Acc sum = 0;
    for (int k = 0; k < 4; k++, s += pitch)
        sum += cy[k] * static_cast<Acc>(cx[0] * s[0] + cx[1] * s[1] + cx[2] * s[2] + cx[3] * s[3]);
    return ShiftDivide<22, roundBias>(sum);
}


//****************************************************************************
// move plane of nextp frame to dstp for motion compensation by trc, trm with NEAREST pixels
//
template <typename PixelType>
static void compensate_plane_nearest(uint8_t * MVU_RESTRICT dstp8, const uint8_t * MVU_RESTRICT srcp8, ptrdiff_t pitch, int row_size, int height, const transform *tr, int mirror, int border, int *work1row_size, int blurmax) {
    // if border >=0, then we fill empty edge (border) pixels by that value
    // work1row_size is work array, it must have size >= 1*row_size

    // if mirror > 0, than we fill empty edge (border) pixels by mirrored (reflected) pixels from border,
    // according to bit set of "mirror" parameter:                   (added in v.0.9)
    // mirror = 1 - only top
    // mirror = 2 - only bottom
    // mirror = 4 - only left
    // mirror = 8 - only right
    // any combination - sum of above

    const PixelType *srcp = (const PixelType *)srcp8;
    PixelType *dstp = (PixelType *)dstp8;

    pitch /= sizeof(PixelType);

    // Keep every float->int cast below in range; see ClampTransformShift.
    const transform trClamped = ClampTransformShift(*tr, row_size, height);
    tr = &trClamped;

    // for mirror

    bool mtop = (mirror & MIRROR_TOP) != 0;
    bool mbottom = (mirror & MIRROR_BOTTOM) != 0;
    bool mleft = (mirror & MIRROR_LEFT) != 0;
    bool mright = (mirror & MIRROR_RIGHT) != 0;

    //    select if rotation, zoom?

    if (tr->dxy == 0.0f && tr->dyx == 0.0f && tr->dxx == 1.0f && tr->dyy == 1.0f) { // only translation - fast

        const int inttr0 = (int)floorf(tr->dxc + 0.5f); // constant across the whole plane

        // out-of-frame columns: mirror or border fill (matches the per-pixel chain it replaces)
        auto edge_pixel = [&](ptrdiff_t w0, int row) {
            int rowleft = inttr0 + row;
            if (rowleft < 0 && mleft) {
                if (blurmax > 0) {
                    int blurlen = std::min(blurmax, -rowleft);
                    dstp[row] = BlurredMirror(srcp + w0, -rowleft - blurlen + 1, blurlen, row_size);
                } else { // no blur
                    dstp[row] = srcp[w0 + std::clamp(-rowleft, 0, row_size - 1)]; // not very precise - may be bicubic?
                }
            } else if (rowleft >= row_size && mright) {
                if (blurmax > 0) {
                    int blurlen = std::min(blurmax, rowleft - row_size + 1);
                    dstp[row] = BlurredMirror(srcp + w0, row_size + row_size - rowleft - 2, blurlen, row_size);
                } else { // no blur
                    dstp[row] = srcp[w0 + std::clamp(row_size + row_size - rowleft - 2, 0, row_size - 1)]; // not very precise - may be bicubic?
                }
            } else if (border >= 0) { // if shifted point is out of frame, fill using border value
                dstp[row] = border;
            }
        };

        // central span where the source column is in-frame (0 <= inttr0+row < row_size):
        // a straight shifted copy with no per-pixel bounds test.
        const int goodstart = std::clamp(-inttr0, 0, row_size);
        const int goodend = std::clamp(row_size - inttr0, 0, row_size);

        for (int h = 0; h < height; h++) {

            float ysrc = tr->dyc + h;
            int hlow = (int)floorf(ysrc + 0.5f);

            if (hlow < 0 && mtop)
                hlow = -hlow; // mirror borders
            if (hlow >= height && mbottom)
                hlow = height + height - hlow - 2;

            ptrdiff_t w0 = hlow * pitch;
            if ((hlow >= 0) && (hlow < height)) { // middle lines
                for (int row = 0; row < goodstart; row++)
                    edge_pixel(w0, row);
                for (int row = goodstart; row < goodend; row++)
                    dstp[row] = srcp[w0 + inttr0 + row];
                for (int row = goodend; row < row_size; row++)
                    edge_pixel(w0, row);
            } else if (border >= 0) { // out lines
                for (int row = 0; row < row_size; row++) {
                    dstp[row] = border;
                }
            }

            dstp += pitch; // next line
        }
    }
    //-----------------------------------------------------------------------------
    else if (tr->dxy == 0.0f && tr->dyx == 0.0f) { // no rotation, only zoom and translation  - fast

        int *rowleftwork = work1row_size;

        // prepare positions   (they are not dependent from h) for fast processing
        for (int row = 0; row < row_size; row++) {
            float xsrc = tr->dxc + tr->dxx * row;
            rowleftwork[row] = (int)floorf(xsrc + 0.5f);
        }


        for (int h = 0; h < height; h++) {

            float ysrc = tr->dyc + tr->dyy * h;

            int hlow = (int)floorf(ysrc + 0.5f);

            if (hlow < 0 && mtop)
                hlow = -hlow; // mirror borders
            if (hlow >= height && mbottom)
                hlow = height + height - hlow - 2;

            ptrdiff_t w0 = hlow * pitch;
            if ((hlow >= 0) && (hlow < height)) { // incide


                for (int row = 0; row < row_size; row++) {

                    int rowleft = rowleftwork[row];

                    if ((rowleft >= 0) && (rowleft < row_size)) {
                        dstp[row] = srcp[w0 + rowleft];
                    } else if (rowleft < 0 && mleft) {
                        if (blurmax > 0) {
                            int blurlen = std::min(blurmax, -rowleft);
                            dstp[row] = BlurredMirror(srcp + w0, -rowleft - blurlen + 1, blurlen, row_size);
                        } else { // no blur
                            dstp[row] = srcp[w0 + std::clamp(-rowleft, 0, row_size - 1)]; // not very precise - may be bicubic?
                        }
                    } else if (rowleft >= row_size && mright) {
                        if (blurmax > 0) {
                            int blurlen = std::min(blurmax, rowleft - row_size + 1);
                            dstp[row] = BlurredMirror(srcp + w0, row_size + row_size - rowleft - 2, blurlen, row_size);
                        } else { // no blur
                            dstp[row] = srcp[w0 + std::clamp(row_size + row_size - rowleft - 2, 0, row_size - 1)]; // not very precise - may be bicubic?
                        }
                    } else if (border >= 0) { // if shifted point is out of frame, fill using border value
                        dstp[row] = border;
                    }
                } // end for
            } else if (border >= 0) { // out lines
                for (int row = 0; row < row_size; row++) {
                    dstp[row] = border;
                }
            }

            dstp += pitch; // next line
        }
    }
    //-----------------------------------------------------------------------------
    else { // rotation, zoom and translation - slow

        for (int h = 0; h < height; h++) {

            float xsrc = tr->dxc + tr->dxy * h; // part not dependent from row
            float ysrc = tr->dyc + tr->dyy * h;

            for (int row = 0; row < row_size; row++) {

                int rowleft = (int)(xsrc + 0.5f); // use simply fast (int), not floor(), since followed check

                int hlow = (int)(ysrc + 0.5f); // use simply fast  (int), not floor(), since followed check


                if ((rowleft >= 0) && (rowleft < row_size) && (hlow >= 0) && (hlow < height)) {
                    dstp[row] = srcp[hlow * pitch + rowleft];
                } else { // try fill by mirror. Probability of these cases is small
                    if (hlow < 0 && mtop)
                        hlow = -hlow; // mirror borders
                    if (hlow >= height && mbottom)
                        hlow = height + height - hlow - 2;
                    if (rowleft < 0 && mleft)
                        rowleft = -rowleft;
                    if (rowleft >= row_size && mright)
                        rowleft = row_size + row_size - rowleft - 2;
                    // check mirrowed
                    if ((rowleft >= 0) && (rowleft < row_size) && (hlow >= 0) && (hlow < height)) {
                        dstp[row] = srcp[hlow * pitch + rowleft];
                    } else if (border >= 0) { // if shifted point is out of frame, fill using border value
                        dstp[row] = border;
                    }
                }
                xsrc += tr->dxx; // next
                ysrc += tr->dyx;
            } // end for row

            dstp += pitch; // next line
        } //end for h
    } // end if rotation
}


//****************************************************************************
// move plane of nextp frame to dstp for motion compensation by transform tr[]
// with BILINEAR interpolation of discrete neighbour source pixels
//   t[0] = dxc, t[1] = dxx, t[2] = dxy, t[3] = dyc, t[4] = dyx, t[5] = dyy
//
template <typename PixelType>
static void compensate_plane_bilinear(uint8_t * MVU_RESTRICT dstp8, const uint8_t * MVU_RESTRICT srcp8, ptrdiff_t pitch, int row_size, int height, const transform *tr, int mirror, int border, int *work2row_size, int blurmax) {
    // work2row_size is work array, it must have size >= 2*row_size

    const PixelType *srcp = (const PixelType *)srcp8;
    PixelType *dstp = (PixelType *)dstp8;

    pitch /= sizeof(PixelType);

    // Keep every float->int cast below in range; see ClampTransformShift.
    const transform trClamped = ClampTransformShift(*tr, row_size, height);
    tr = &trClamped;

    // for mirror
    bool mtop = (mirror & MIRROR_TOP) != 0;
    bool mbottom = (mirror & MIRROR_BOTTOM) != 0;
    bool mleft = (mirror & MIRROR_LEFT) != 0;
    bool mright = (mirror & MIRROR_RIGHT) != 0;

    // 1D bilinear interpolation weights for a sub-pixel position in the integer
    // grid (sx = i/32):  cx0 = (1-sx), cx1 = sx (and likewise cy). Scaled by 32.
    // Pure constant, so evaluate it at compile time (no runtime init, no guard).
    static constexpr std::array<int, 66> intcoef = [] {
        std::array<int, 66> t{};
        for (int i = 0; i <= 32; i++) {
            t[i * 2] = 32 - i;
            t[i * 2 + 1] = i;
        }
        return t;
    }();

    //    select if rotation, zoom?

    if (tr->dxy == 0.0f && tr->dyx == 0.0f && tr->dxx == 1.0f && tr->dyy == 1.0f) { // only translation - fast

        // x-direction quantities and the good/bad row spans are constant across the
        // whole plane (translation only), so compute them once.
        const int inttr0 = (int)floorf(tr->dxc);
        const int ix2 = 2 * ((int)floorf((tr->dxc - inttr0) * 32));

        int rowgoodstart, rowgoodend, rowbadstart, rowbadend;
        if (inttr0 >= 0) {
            rowgoodstart = 0;
            rowgoodend = std::max(0, row_size - 1 - inttr0); // clamp: empty good span for full-width pans
            rowbadstart = rowgoodend;
            rowbadend = row_size;
        } else {
            rowbadstart = 0;
            rowbadend = std::min(row_size, -inttr0); // clamp: bad span cannot exceed the row
            rowgoodstart = rowbadend;
            rowgoodend = row_size;
        }
        //                int rowgoodendpaired = (rowgoodend/2)*2; //even - but it was a little not optimal
        const int rowgoodendpaired = rowgoodstart + ((rowgoodend - rowgoodstart) / 2) * 2; //even length - small fix in v.1.8

        int prev_iy2 = -1;
        int intcoef2d[4];

        for (int h = 0; h < height; h++) {

            float ysrc = tr->dyc + h;
            int hlow = (int)floorf(ysrc);
            int iy2 = 2 * ((int)floorf((ysrc - hlow) * 32));

            if (iy2 != prev_iy2) { // sub-pixel y weight is constant in translation mode; rebuild only on change
                for (int j = 0; j < 2; j++) {
                    for (int i = 0; i < 2; i++) {
                        intcoef2d[j * 2 + i] = (intcoef[j + iy2] * intcoef[i + ix2]); // 4 coeff. for bilinear 2D
                    }
                }
                prev_iy2 = iy2;
            }

            if (hlow < 0 && mtop)
                hlow = -hlow; // mirror borders
            if (hlow >= height && mbottom)
                hlow = height + height - hlow - 2;

            ptrdiff_t w0 = hlow * pitch;

            if ((hlow >= 0) && (hlow < height - 1)) { // middle lines

                ptrdiff_t w = w0 + inttr0 + rowgoodstart;
                for (int row = rowgoodstart; row < rowgoodendpaired; row += 2) { // paired unroll for speed
                    //  x,y point is in square: (rowleft,hlow) to (rowleft+1,hlow+1)
                    dstp[row] = static_cast<PixelType>(ShiftDivide<10, 0>(intcoef2d[0] * srcp[w] + intcoef2d[1] * srcp[w + 1] + intcoef2d[2] * srcp[w + pitch] + intcoef2d[3] * srcp[w + pitch + 1])); // i.e. divide by 32*32
                    dstp[row + 1] = static_cast<PixelType>(ShiftDivide<10, 0>(intcoef2d[0] * srcp[w + 1] + intcoef2d[1] * srcp[w + 2] + intcoef2d[2] * srcp[w + pitch + 1] + intcoef2d[3] * srcp[w + pitch + 2])); // i.e. divide by 32*32
                    w += 2;
                }
                for (int row = std::max(rowgoodendpaired, rowgoodstart); row < rowgoodend; row++) { // process leftover odd pixel (if any); guarded against empty span
                    w = w0 + inttr0 + row;
                    dstp[row] = static_cast<PixelType>(ShiftDivide<10, 0>(intcoef2d[0] * srcp[w] + intcoef2d[1] * srcp[w + 1] +
                                 intcoef2d[2] * srcp[w + pitch] + intcoef2d[3] * srcp[w + pitch + 1])); // i.e. divide by 32*32
                }
                for (int row = rowbadstart; row < rowbadend; row++) {
                    int rowleft = inttr0 + row;

                    if (rowleft < 0 && mleft) {
                        if (blurmax > 0) {
                            int blurlen = std::min(blurmax, -rowleft);
                            dstp[row] = BlurredMirror(srcp + w0, -rowleft - blurlen + 1, blurlen, row_size);
                        } else { // no blur
                            dstp[row] = srcp[w0 + std::clamp(-rowleft, 0, row_size - 1)]; // not very precise - may be bicubic?
                        }
                    } else if (rowleft >= row_size - 1 && mright) {
                        if (blurmax > 0) {
                            int blurlen = std::min(blurmax, rowleft - row_size + 2);
                            dstp[row] = BlurredMirror(srcp + w0, row_size + row_size - rowleft - 2, blurlen, row_size);
                        } else { // no blur
                            dstp[row] = srcp[w0 + std::clamp(row_size + row_size - rowleft - 2, 0, row_size - 1)]; // not very precise - may be bicubic?
                        }
                    } else if (border >= 0) { // if shifted point is out of frame, fill using border value
                        dstp[row] = border;
                    }

                } // end for
            } else if (hlow == height - 1) { // edge (bottom) line
                for (int row = 0; row < row_size; row++) {
                    int rowleft = inttr0 + row;
                    if ((rowleft >= 0) && (rowleft < row_size)) {
                        dstp[row] = srcp[w0 + rowleft]; // nearest pixel, may be bilinear is better
                    } else if (rowleft < 0 && mleft) {
                        dstp[row] = srcp[w0 + std::clamp(-rowleft, 0, row_size - 1)];
                    } else if (rowleft >= row_size - 1 && mright) {
                        dstp[row] = srcp[w0 + std::clamp(row_size + row_size - rowleft - 2, 0, row_size - 1)];
                    } else if (border >= 0) { // left or right
                        dstp[row] = border;
                    }
                }
            } else if (border >= 0) { // out lines
                for (int row = 0; row < row_size; row++) {
                    dstp[row] = border;
                }
            }

            dstp += pitch; // next line
        }
    }
    //-----------------------------------------------------------------------------
    else if (tr->dxy == 0.0f && tr->dyx == 0.0f) { // no rotation, only zoom and translation  - fast

        int *rowleftwork = work2row_size;
        int *ix2work = rowleftwork + row_size;

        // prepare positions   (they are not dependent from h) for fast processing
        for (int row = 0; row < row_size; row++) {
            float xsrc = tr->dxc + tr->dxx * row;
            rowleftwork[row] = (int)floorf(xsrc);
            int rowleft = rowleftwork[row];
            ix2work[row] = 2 * ((int)floorf((xsrc - rowleft) * 32));
        }

        // 2D bilinear weight table (outer product of the 1D weights); a pure
        // constant, so evaluate it at compile time (no runtime init, no guard).
        static constexpr std::array<int, 66 * 66> intcoef2dzoom = [] {
            std::array<int, 66 * 66> t{};
            for (int j = 0; j < 66; j++)
                for (int i = 0; i < 66; i++)
                    t[j * 66 + i] = intcoef[j] * intcoef[i];
            return t;
        }();

        for (int h = 0; h < height; h++) {

            float ysrc = tr->dyc + tr->dyy * h;

            int hlow = (int)floorf(ysrc);
            int iy2 = 2 * ((int)floorf((ysrc - hlow) * 32));

            if (hlow < 0 && mtop)
                hlow = -hlow; // mirror borders
            if (hlow >= height && mbottom)
                hlow = height + height - hlow - 2;

            ptrdiff_t w0 = hlow * pitch;

            if ((hlow >= 0) && (hlow < height - 1)) { // incide

                const int *rowcoef = intcoef2dzoom.data() + iy2 * 66; // table row for this sub-pixel y


                for (int row = 0; row < row_size; row++) {

                    int rowleft = rowleftwork[row];

                    //  x,y point is in square: (rowleft,hlow) to (rowleft+1,hlow+1)

                    if ((rowleft >= 0) && (rowleft < row_size - 1)) {

                        int ix2 = ix2work[row];
                        ptrdiff_t w = w0 + rowleft;

                        auto pixel = ShiftDivide<10, 0>(rowcoef[ix2] * srcp[w] + rowcoef[ix2 + 1] * srcp[w + 1] +
                                 rowcoef[ix2 + 66] * srcp[w + pitch] + rowcoef[ix2 + 67] * srcp[w + pitch + 1]);

                        dstp[row] = static_cast<PixelType>(pixel); // maxmin disabled in v1.6
                    } else if (rowleft < 0 && mleft) {
                        if (blurmax > 0) {
                            int blurlen = std::min(blurmax, -rowleft);
                            dstp[row] = BlurredMirror(srcp + w0, -rowleft - blurlen + 1, blurlen, row_size);
                        } else { // no blur
                            dstp[row] = srcp[w0 + std::clamp(-rowleft, 0, row_size - 1)];
                        }
                    } else if (rowleft >= row_size - 1 && mright) {
                        if (blurmax > 0) {
                            int blurlen = std::min(blurmax, rowleft - row_size + 2);
                            dstp[row] = BlurredMirror(srcp + w0, row_size + row_size - rowleft - 2, blurlen, row_size);
                        } else { // no blur
                            dstp[row] = srcp[w0 + std::clamp(row_size + row_size - rowleft - 2, 0, row_size - 1)]; // not very precise - may be bicubic?
                        }
                    } else if (border >= 0) { // if shifted point is out of frame, fill using border value
                        dstp[row] = border;
                    }
                } // end for
            } else if (hlow == height - 1) { // edge ( bottom) lines
                for (int row = 0; row < row_size; row++) {
                    int rowleft = rowleftwork[row];
                    if ((rowleft >= 0) && (rowleft < row_size)) {
                        dstp[row] = srcp[rowleft + hlow * pitch]; // nearest pixel, may be bilinear is better
                    } else if (border >= 0) { // left or right
                        dstp[row] = border;
                    }
                }
            } else if (border >= 0) { // out lines
                for (int row = 0; row < row_size; row++) {
                    dstp[row] = border;
                }
            }

            dstp += pitch; // next line
        }
    }
    //-----------------------------------------------------------------------------
    else { // rotation, zoom and translation - slow

        for (int h = 0; h < height; h++) {

            float xsrc = tr->dxc + tr->dxy * h; // part not dependent from row
            float ysrc = tr->dyc + tr->dyy * h;

            for (int row = 0; row < row_size; row++) {

                int rowleft = (int)(xsrc); // use simply fast (int), not floor(), since followed check >1
                float sx = xsrc - rowleft;
                if (sx < 0) {
                    sx += 1;
                    rowleft -= 1;
                }

                int hlow = (int)(ysrc); // use simply fast  (int), not floor(), since followed check >1
                float sy = ysrc - hlow;
                if (sy < 0) {
                    sy += 1;
                    hlow -= 1;
                }

                //  x,y point is in square: (rowleft,hlow) to (rowleft+1,hlow+1)


                if ((rowleft >= 0) && (rowleft < row_size - 1) && (hlow >= 0) && (hlow < height - 1)) {

                    int ix2 = ((int)(sx * 32)) << 1; // i.e. *2
                    int iy2 = ((int)(sy * 32)) << 1; // i.e. *2
                    ptrdiff_t w0 = rowleft + hlow * pitch;

                    auto pixel = ShiftDivide<10, 0>((intcoef[ix2] * srcp[w0] + intcoef[ix2 + 1] * srcp[w0 + 1]) * intcoef[iy2] +
                             (intcoef[ix2] * srcp[w0 + pitch] + intcoef[ix2 + 1] * srcp[w0 + pitch + 1]) * intcoef[iy2 + 1]);

                    dstp[row] = static_cast<PixelType>(pixel); //maxmin disabled in v1.6
                } else {
                    if (hlow < 0 && mtop)
                        hlow = -hlow; // mirror borders
                    if (hlow >= height && mbottom)
                        hlow = height + height - hlow - 2;
                    if (rowleft < 0 && mleft)
                        rowleft = -rowleft;
                    if (rowleft >= row_size && mright)
                        rowleft = row_size + row_size - rowleft - 2;
                    // check mirrowed
                    if ((rowleft >= 0) && (rowleft < row_size) && (hlow >= 0) && (hlow < height)) {
                        dstp[row] = srcp[hlow * pitch + rowleft];
                    } else if (border >= 0) { // if shifted point is out of frame, fill using border value
                        dstp[row] = border;
                    }
                }
                xsrc += tr->dxx; // next
                ysrc += tr->dyx;
            } // end for row

            dstp += pitch; // next line
        } //end for h
    } // end if rotation
}


//****************************************************************************
// move plane of nextp frame to dstp for motion compensation by transform tr[]
// with BICUBIC interpolation of discrete neighbour source pixels
//
//   t[0] = dxc, t[1] = dxx, t[2] = dxy, t[3] = dyc, t[4] = dyx, t[5] = dyy
//
template <typename PixelType>
static void compensate_plane_bicubic(uint8_t * MVU_RESTRICT dstp8, const uint8_t * MVU_RESTRICT srcp8, ptrdiff_t pitch, int row_size, int height, const transform *tr, int mirror, int border, int *work2width1030, int blurmax, int pixel_max) {
    // work2width1030 is integer work array, it must have size >= 2*row_size

    const PixelType *srcp = (const PixelType *)srcp8;
    PixelType *dstp = (PixelType *)dstp8;

    pitch /= sizeof(PixelType);

    // Keep every float->int cast below in range; see ClampTransformShift.
    const transform trClamped = ClampTransformShift(*tr, row_size, height);
    tr = &trClamped;

    // for mirror
    bool mtop = (mirror & MIRROR_TOP) != 0;
    bool mbottom = (mirror & MIRROR_BOTTOM) != 0;
    bool mleft = (mirror & MIRROR_LEFT) != 0;
    bool mright = (mirror & MIRROR_RIGHT) != 0;

    // prepare interpolation coefficients tables
    // for position of xsrc in integer grid
    //        sx = (xsrc-rowleft);
    //        sy = (ysrc-hlow);
    //
    //            cx0 = -sx*(1-sx)*(1-sx);
    //            cx1 = (1-2*sx*sx+sx*sx*sx);
    //            cx2 =  sx*(1+sx-sx*sx);
    //            cx3 =  -sx*sx*(1-sx);
    //
    //            cy0 = -sy*(1-sy)*(1-sy);
    //            cy1 = (1-2*sy*sy+sy*sy*sy);
    //            cy2 =  sy*(1+sy-sy*sy);
    //            cy3 =  -sy*sy*(1-sy);
    //
    // now sx = i/256, sy = j/256  (discrete approximation)

    // float coeff. are changed by integer coeff. scaled by 256*256*256/8192 = 2048
    // Pure constant, so evaluate it at compile time (no runtime init, no guard).
    static constexpr std::array<int, 1028> intcoef = [] {
        std::array<int, 1028> t{};
        for (int i = 0; i <= 256; i++) { // 257 steps, 1028 numbers
            t[i * 4] = -((i * (256 - i) * (256 - i))) / 8192;
            t[i * 4 + 1] = (256 * 256 * 256 - 2 * 256 * i * i + i * i * i) / 8192;
            t[i * 4 + 2] = (i * (256 * 256 + 256 * i - i * i)) / 8192;
            t[i * 4 + 3] = -(i * i * (256 - i)) / 8192;
        }
        return t;
    }();

    //    select if rotation, zoom

    if (tr->dxy == 0.0f && tr->dyx == 0.0f && tr->dxx == 1.0f && tr->dyy == 1.0f) { // only translation - fast

        // x-direction quantities are constant across the whole plane
        const int inttr3 = (int)floorf(tr->dyc);
        const int inttr0 = (int)floorf(tr->dxc);
        const int ix4 = 4 * ((int)((tr->dxc - inttr0) * 256));

        // edge/border columns for a middle line (everything the central 16-tap
        // path cannot handle); identical to the per-pixel chain it replaces.
        auto middle_edge = [&](ptrdiff_t w0, int row) {
            int rowleft = inttr0 + row;
            if (rowleft < 0 && mleft) {
                if (blurmax > 0) {
                    int blurlen = std::min(blurmax, -rowleft);
                    dstp[row] = BlurredMirror(srcp + w0, -rowleft - blurlen + 1, blurlen, row_size);
                } else { // no blur
                    dstp[row] = srcp[w0 + std::clamp(-rowleft, 0, row_size - 1)]; // not very precise - may be bicubic?
                }
            } else if (rowleft >= row_size && mright) {
                if (blurmax > 0) {
                    int blurlen = std::min(blurmax, rowleft - row_size + 1);
                    dstp[row] = BlurredMirror(srcp + w0, row_size + row_size - rowleft - 2, blurlen, row_size);
                } else { // no blur
                    dstp[row] = srcp[w0 + std::clamp(row_size + row_size - rowleft - 2, 0, row_size - 1)]; // not very precise - may be bicubic?
                }
            } else if (rowleft == 0 || rowleft == row_size - 1 || rowleft == row_size - 2) { // edges
                dstp[row] = srcp[w0 + rowleft];
            } else if (border >= 0) { // if shifted point is out of frame, fill using border value
                dstp[row] = border;
            }
        };

        // central span where the 4x4 bicubic stencil is fully in-frame (1 <= inttr0+row < row_size-2)
        const int fast_start = std::clamp(1 - inttr0, 0, row_size);
        const int fast_end = std::clamp(row_size - 2 - inttr0, fast_start, row_size);

        // The filter is applied separably, like in the zoom and rotation paths, so the weights sum to exactly 1 (a table of
        // the 2D products truncated to 1/2048 doesn't, and makes flat areas up to 0.2% brighter or darker depending on the
        // shift). The horizontal weights are the same for the whole plane, so each source row is filtered horizontally
        // once and kept for the four output rows that use it: the rows hlow-1..hlow+2 one output row needs land in
        // different slots r & 3.
        const int *cx = intcoef.data() + ix4;
        using RowSum = std::conditional_t<std::is_integral_v<PixelType>, int, float>;
        using Acc = std::conditional_t<std::is_integral_v<PixelType>, std::conditional_t<sizeof(PixelType) == 1, int, int64_t>, float>; // 8 bit fits in an int
        std::vector<RowSum> rowsums(4 * static_cast<size_t>(row_size));
        int rowsumsRow[4] = { -1, -1, -1, -1 };
        auto rowsum = [&](int r) {
            RowSum *sums = rowsums.data() + (r & 3) * static_cast<size_t>(row_size);
            if (rowsumsRow[r & 3] != r) {
                const PixelType *s = srcp + r * pitch + inttr0 - 1;
                for (int row = fast_start; row < fast_end; row++)
                    sums[row] = cx[0] * s[row] + cx[1] * s[row + 1] + cx[2] * s[row + 2] + cx[3] * s[row + 3];
                rowsumsRow[r & 3] = r;
            }
            return static_cast<const RowSum *>(sums);
        };

        for (int h = 0; h < height; h++) {

            float ysrc = tr->dyc + h;
            int hlow = (int)floorf(ysrc);
            int iy4 = 4 * ((int)((ysrc - hlow) * 256));
            const int *cy = intcoef.data() + iy4;

            if (hlow < 0 && mtop)
                hlow = -hlow; // mirror borders
            if (hlow >= height && mbottom)
                hlow = height + height - hlow - 2;

            ptrdiff_t w0 = hlow * pitch;

            if ((hlow >= 1) && (hlow < height - 2)) { // middle lines

                for (int row = 0; row < fast_start; row++)
                    middle_edge(w0, row);
                const RowSum *s0 = rowsum(hlow - 1), *s1 = rowsum(hlow), *s2 = rowsum(hlow + 1), *s3 = rowsum(hlow + 2);
                for (int row = fast_start; row < fast_end; row++) {
                    auto pixel = ShiftDivide<22, 1 << 21>(cy[0] * static_cast<Acc>(s0[row]) + cy[1] * static_cast<Acc>(s1[row]) +
                                                         cy[2] * static_cast<Acc>(s2[row]) + cy[3] * static_cast<Acc>(s3[row])); // rounded
                    dstp[row] = static_cast<PixelType>(ClampIntToRange(pixel, pixel_max));
                }
                for (int row = fast_end; row < row_size; row++)
                    middle_edge(w0, row);

            } else if (hlow == 0 || hlow == height - 2) { // near edge (top-1, bottom-1) lines
                for (int row = 0; row < row_size; row++) {
                    int rowleft = inttr0 + row;
                    float sx = tr->dxc - inttr0;
                    float sy = tr->dyc - inttr3;
                    if ((rowleft >= 0) && (rowleft < row_size - 1)) { // bug fixed for right edge in v.1.1.1
                        ptrdiff_t w = w0 + rowleft;
                        dstp[row] = TruncatedPixel<PixelType>((1.0 - sy) * ((1.0 - sx) * srcp[w] + sx * srcp[w + 1]) +
                                          sy * ((1.0 - sx) * srcp[w + pitch] + sx * srcp[w + pitch + 1]), pixel_max); // bilinear
                    } else if (rowleft == row_size - 1) { // added in v.1.1.1
                        dstp[row] = srcp[rowleft + w0];
                    } else if (rowleft < 0 && mleft) {
                        dstp[row] = srcp[w0 + std::clamp(-rowleft, 0, row_size - 1)]; // not very precise - may be bicubic?
                    } else if (rowleft >= row_size && mright) {
                        dstp[row] = srcp[w0 + std::clamp(row_size + row_size - rowleft - 2, 0, row_size - 1)];
                    } else if (border >= 0) { // left or right
                        dstp[row] = border;
                    }
                }
            } else if (hlow == height - 1) { // bottom line
                for (int row = 0; row < row_size; row++) {
                    int rowleft = inttr0 + row;
                    if (rowleft >= 0 && rowleft < row_size) {
                        dstp[row] = srcp[w0 + rowleft];
                    } else if (rowleft < 0 && mleft) {
                        dstp[row] = srcp[w0 + std::clamp(-rowleft, 0, row_size - 1)]; // not very precise - may be bicubic?
                    } else if (rowleft >= row_size && mright) {
                        dstp[row] = srcp[w0 + std::clamp(row_size + row_size - rowleft - 2, 0, row_size - 1)];
                    } else if (border >= 0) { // left or right
                        dstp[row] = border;
                    }
                }
            } else if (border >= 0) { // out lines
                for (int row = 0; row < row_size; row++) {
                    dstp[row] = border;
                }
            }

            dstp += pitch; // next line
        }
    }
    //-----------------------------------------------------------------------------
    else if (tr->dxy == 0.0f && tr->dyx == 0.0f) { // no rotation, only zoom and translation  - fast

        int *rowleftwork = work2width1030;
        int *ix4work = work2width1030 + row_size;

        // prepare positions   (they are not dependent from h) for fast processing
        for (int row = 0; row < row_size; row++) {
            float xsrc = tr->dxc + tr->dxx * row;
            rowleftwork[row] = (int)floorf(xsrc);
            int rowleft = rowleftwork[row];
            ix4work[row] = 4 * ((int)((xsrc - rowleft) * 256));
        }


        for (int h = 0; h < height; h++) {

            float ysrc = tr->dyc + tr->dyy * h;

            int hlow = (int)floorf(ysrc);
            int iy4 = 4 * ((int)((ysrc - hlow) * 256));

            float sy = ysrc - hlow;

            if (hlow < 0 && mtop)
                hlow = -hlow; // mirror borders
            if (hlow >= height && mbottom)
                hlow = height + height - hlow - 2;

            ptrdiff_t w0 = hlow * pitch;
            if ((hlow >= 1) && (hlow < height - 2)) { // incide

                for (int row = 0; row < row_size; row++) {

                    int rowleft = rowleftwork[row];

                    //  x,y point is in square: (rowleft,hlow) to (rowleft+1,hlow+1)

                    if ((rowleft >= 1) && (rowleft < row_size - 2)) {

                        auto pixel = Bicubic4x4<0>(srcp + w0 + rowleft, pitch, intcoef.data() + ix4work[row], intcoef.data() + iy4);
                        dstp[row] = static_cast<PixelType>(ClampIntToRange(pixel, pixel_max));
                    } else if (rowleft < 0 && mleft) {
                        if (blurmax > 0) {
                            int blurlen = std::min(blurmax, -rowleft);
                            dstp[row] = BlurredMirror(srcp + w0, -rowleft - blurlen + 1, blurlen, row_size);
                        } else {
                            dstp[row] = srcp[w0 + std::clamp(-rowleft, 0, row_size - 1)]; // not very precise - may be bicubic?
                        }
                    } else if (rowleft >= row_size && mright) {
                        if (blurmax > 0) {
                            int blurlen = std::min(blurmax, rowleft - row_size + 1);
                            dstp[row] = BlurredMirror(srcp + w0, row_size + row_size - rowleft - 2, blurlen, row_size);
                        } else { // no blur
                            dstp[row] = srcp[w0 + std::clamp(row_size + row_size - rowleft - 2, 0, row_size - 1)]; // not very precise - may be bicubic?
                        }
                    } else if (rowleft == 0 || rowleft == row_size - 1 || rowleft == row_size - 2) { // edges
                        dstp[row] = srcp[w0 + rowleft];
                    } else if (border >= 0) { // if shifted point is out of frame, fill using border value
                        dstp[row] = border;
                    }
                } // end for
            } else if (hlow == 0 || hlow == height - 2) { // near edge (top-1, bottom-1) lines
                for (int row = 0; row < row_size; row++) {
                    int rowleft = rowleftwork[row];
                    if ((rowleft >= 0) && (rowleft < row_size - 1)) { // bug fixed for right bound in v.1.10.0
                        float xsrc = tr->dxc + tr->dxx * row;
                        float sx = xsrc - rowleft;
                        ptrdiff_t w = w0 + rowleft;
                        dstp[row] = TruncatedPixel<PixelType>((1.0 - sy) * ((1.0 - sx) * srcp[w] + sx * srcp[w + 1]) +
                                      sy * ((1.0 - sx) * srcp[w + pitch] + sx * srcp[w + pitch + 1]), pixel_max); // bilinear
                    } else if (rowleft == row_size - 1) { // added in v.1.1.1
                        dstp[row] = srcp[rowleft + w0];
                    } else if (rowleft < 0 && mleft) {
                        dstp[row] = srcp[w0 + std::clamp(-rowleft, 0, row_size - 1)]; // not very precise - may be bicubic?
                    } else if (rowleft >= row_size && mright) {
                        dstp[row] = srcp[w0 + std::clamp(row_size + row_size - rowleft - 2, 0, row_size - 1)];
                    } else if (border >= 0) { // left or right
                        dstp[row] = border;
                    }
                }
            } else if (hlow == height - 1) { // bottom line
                for (int row = 0; row < row_size; row++) {
                    int rowleft = rowleftwork[row];
                    if (rowleft >= 0 && rowleft < row_size) {
                        dstp[row] = (srcp[w0 + rowleft] + srcp[w0 + rowleft - pitch]) / 2; // for some smoothing
                    } else if (rowleft < 0 && mleft) {
                        dstp[row] = srcp[w0 + std::clamp(-rowleft, 0, row_size - 1)];
                    } else if (rowleft >= row_size && mright) {
                        dstp[row] = srcp[w0 + std::clamp(row_size + row_size - rowleft - 2, 0, row_size - 1)];
                    } else if (border >= 0) { // left or right
                        dstp[row] = border;
                    }
                }
            } else if (border >= 0) { // out lines
                for (int row = 0; row < row_size; row++) {
                    // bug fixed here in v. 0.9.1 (access violation - bad w0)
                    /*                    rowleft = rowleftwork[row];
                    if (rowleft >=0 && rowleft < row_size) {
                        dstp[row] = srcp[w0+rowleft];
                    }
                    else if ( rowleft < 0 && mleft) {
                        dstp[row] = srcp[w0-rowleft];       // not very precise - may be bicubic?
                    }
                    else if ( rowleft >= row_size && mright) {
                        dstp[row] = srcp[w0+row_size + row_size - rowleft -2];
                    }
                    else  if (border >=0 ){ // left or right
*/
                    dstp[row] = border;
                    //                    }
                }
            }

            dstp += pitch; // next line
        }
    }
    //-----------------------------------------------------------------------------
    else { // rotation, zoom and translation - slow

        for (int h = 0; h < height; h++) {

            for (int row = 0; row < row_size; row++) {

                float xsrc = tr->dxc + tr->dxx * row + tr->dxy * h;
                float ysrc = tr->dyc + tr->dyx * row + tr->dyy * h;
                int rowleft = (int)(xsrc); // use simply fast (int), not floor(), since followed check >1
                if (xsrc < rowleft) {
                    rowleft -= 1;
                }

                int hlow = (int)(ysrc); // use simply fast  (int), not floor(), since followed check >1
                if (ysrc < hlow) {
                    hlow -= 1;
                }

                //  x,y point is in square: (rowleft,hlow) to (rowleft+1,hlow+1)

                if ((rowleft >= 1) && (rowleft < row_size - 2) && (hlow >= 1) && (hlow < height - 2)) {

                    int ix4 = 4 * ((int)((xsrc - rowleft) * 256));
                    int iy4 = ((int)((ysrc - hlow) * 256)) << 2; //changed to shift in v.1.1.1

                    auto pixel = Bicubic4x4<0>(srcp + rowleft + hlow * pitch, pitch, intcoef.data() + ix4, intcoef.data() + iy4);
                    dstp[row] = static_cast<PixelType>(ClampIntToRange(pixel, pixel_max));
                } else {
                    if (hlow < 0 && mtop)
                        hlow = -hlow; // mirror borders
                    if (hlow >= height && mbottom)
                        hlow = height + height - hlow - 2;
                    if (rowleft < 0 && mleft)
                        rowleft = -rowleft;
                    if (rowleft >= row_size && mright)
                        rowleft = row_size + row_size - rowleft - 2;
                    // check mirrowed
                    if ((rowleft >= 0) && (rowleft < row_size) && (hlow >= 0) && (hlow < height)) {
                        dstp[row] = srcp[hlow * pitch + rowleft];
                    } else if (border >= 0) { // if shifted point is out of frame, fill using border value
                        dstp[row] = border;
                    }
                }
            } // end for row

            dstp += pitch; // next line
        } //end for h
    } // end if rotation
}


template <typename PixelType>
static void compensate_plane(int subpixel, uint8_t *dstp, const uint8_t *srcp, ptrdiff_t pitch, int row_size, int height, const transform *tr, int mirror, int border, int *work, int blurmax, int pixel_max) {
    if (subpixel == 0)
        compensate_plane_nearest<PixelType>(dstp, srcp, pitch, row_size, height, tr, mirror, border, work, blurmax);
    else if (subpixel == 1 || row_size < 2 || height < 2) // bicubic's edge handling reads past planes 1 pixel wide or tall; those are all edge anyway
        compensate_plane_bilinear<PixelType>(dstp, srcp, pitch, row_size, height, tr, mirror, border, work, blurmax);
    else
        compensate_plane_bicubic<PixelType>(dstp, srcp, pitch, row_size, height, tr, mirror, border, work, blurmax, pixel_max);
}


//****************************************************************************
// Moves every plane of src to dst by the luma transform trluma (scaled for subsampled chroma) with the subpixel
// kernel (0 = nearest, 1 = bilinear, 2 = bicubic). Exposed areas are mirrored as the mirror bits say; the rest is filled
// with black luma and neutral chroma if fillBorder is set, else left as dst already holds it.
// work must hold at least 2 * width ints.
static void compensate_frame(const VSFrame *src, VSFrame *dst, const VSVideoFormat &format, const transform &trluma, int subpixel, int mirror, int blur, bool fillBorder, int *work, const VSAPI *vsapi) {
    transform trchroma = trluma;
    int blurchroma = blur;
    if (format.subSamplingW == 1 && format.subSamplingH == 1) { // 420
        trchroma.dxc /= 2;
        trchroma.dyc /= 2;

        blurchroma = blur / 2;
    } else if (format.subSamplingW == 1 && format.subSamplingH == 0) { // 422
        trchroma.dxc /= 2;
        trchroma.dxy /= 2;
        trchroma.dyx *= 2;

        blurchroma = blur / 2;
    }

    for (int plane = 0; plane < format.numPlanes; plane++) {
        const uint8_t *srcp = vsapi->getReadPtr(src, plane);
        int src_width = vsapi->getFrameWidth(src, plane);
        int src_height = vsapi->getFrameHeight(src, plane);
        ptrdiff_t src_pitch = vsapi->getStride(src, plane);

        uint8_t *dstp = vsapi->getWritePtr(dst, plane);

        const transform *tr = plane ? &trchroma : &trluma;
        int planeblur = plane ? blurchroma : blur;

        // a negative border leaves the exposed area alone; float chroma is centred on 0
        int border = -1;
        if (fillBorder)
            border = (plane == 0 || format.sampleType == stFloat) ? 0 : 1 << (format.bitsPerSample - 1);

        if (format.sampleType == stFloat)
            compensate_plane<float>(subpixel, dstp, srcp, src_pitch, src_width, src_height, tr, mirror, border, work, planeblur, 0);
        else if (format.bytesPerSample == 1)
            compensate_plane<uint8_t>(subpixel, dstp, srcp, src_pitch, src_width, src_height, tr, mirror, border, work, planeblur, (1 << format.bitsPerSample) - 1);
        else
            compensate_plane<uint16_t>(subpixel, dstp, srcp, src_pitch, src_width, src_height, tr, mirror, border, work, planeblur, (1 << format.bitsPerSample) - 1);
    }
}
