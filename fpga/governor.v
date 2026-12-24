`timescale 1ns/1ps
// FPGA torque governor speaking MGP (see robots/mgp.py and fpga/README.md).
//
//   uart_rx -> packet parser -> clamp + slew (one joint per clock) -> response streamer -> uart_tx
//                                   |
//                    watchdog ------+  (zero torque if good commands stop for WD_LIMIT clocks)
//
// command  (2N+3 B): 0xA5 | seq | N x int16 LE torque [0.01 N*m] | crc8(seq..data)
// response (2N+4 B): 0x5A | seq | N x int16 LE governed torque  | flags | crc8(seq..flags)
// flags: bit0 CRC error, bit1 clamped, bit2 slew limited, bit3 watchdog tripped
//
// Bit-exact with robots.mgp.GovernorModel; tests/test_fpga.py runs both on the same packets.
// The robot sets N and the per-joint limits (fpga/limits/<robot>.vh, written by
// tools/gen_fpga_limits.py from models/<robot>.xml). Bytes that arrive while a packet is being
// governed or answered are dropped; the host waits for each response before the next command.
module governor #(
    parameter integer N        = 18,
    parameter integer DIV      = 100,          // clocks per UART bit
    parameter integer WD_LIMIT = 5000000,      // clocks without a good packet before tripping
    parameter [16*N-1:0] LIMIT_LO = {16*N{1'b0}},   // signed counts, joint 0 in bits [15:0]
    parameter [16*N-1:0] LIMIT_HI = {16*N{1'b0}},
    parameter [16*N-1:0] SLEW     = {16*N{1'b0}}
) (
    input  wire            clk,
    input  wire            reset,
    input  wire            uart_rx,
    output wire            uart_tx,
    output wire [16*N-1:0] torque,             // governed torques, joint 0 in bits [15:0]
    output reg             torque_update,      // one-clock pulse when `torque` changes
    output reg  [3:0]      last_flags,
    output reg             tripped,
    output reg  [15:0]     packets             // good packets since reset (wraps)
);

localparam [7:0] SYNC_CMD = 8'hA5, SYNC_RSP = 8'h5A;
localparam [3:0] F_CRC = 4'd1, F_CLAMP = 4'd2, F_SLEW = 4'd4, F_WATCHDOG = 4'd8;
localparam integer NB = 2 * N;                 // data bytes per packet
localparam integer RSP_LEN = NB + 4;
localparam integer IW = $clog2(NB + 4) + 1;
localparam integer WW = $clog2(WD_LIMIT + 1) + 1;

function [7:0] crc8_step(input [7:0] c, input [7:0] b);
    integer k;
    reg [7:0] x;
    begin
        x = c ^ b;
        for (k = 0; k < 8; k = k + 1)
            x = x[7] ? ((x << 1) ^ 8'h07) : (x << 1);
        crc8_step = x;
    end
endfunction

// ---------------------------------------------------------------- UART
wire [7:0] rx_data;
wire       rx_valid, rx_ferr;
reg        tx_start;
reg  [7:0] tx_data;
wire       tx_busy;

uart_rx #(.DIV(DIV)) rx_i (.clk(clk), .reset(reset), .rx(uart_rx),
                          .data(rx_data), .valid(rx_valid), .frame_err(rx_ferr));
uart_tx #(.DIV(DIV)) tx_i (.clk(clk), .reset(reset), .start(tx_start), .data(tx_data),
                          .tx(uart_tx), .busy(tx_busy));

// ---------------------------------------------------------------- state
reg [7:0]          buffer [0:NB-1];
reg signed [15:0]  prev   [0:N-1];

genvar g;
generate
    for (g = 0; g < N; g = g + 1) begin : flat
        assign torque[16*g +: 16] = prev[g];
    end
endgenerate

localparam [2:0] P_SYNC = 3'd0, P_SEQ = 3'd1, P_DATA = 3'd2, P_CRC = 3'd3, P_PROC = 3'd4,
                 P_RESP = 3'd5;
reg [2:0]    pstate;
reg [IW-1:0] idx;
reg [7:0]    crc, seqno;
reg [3:0]    flags;
reg [WW-1:0] wd;

// response streamer
reg          sending;
reg [IW-1:0] sidx;
reg [7:0]    scrc;

// one joint of the clamp/slew datapath
reg signed [17:0] v, d, lo, hi, sl, pv;
reg [3:0]         jflags;

integer i;

always @(posedge clk or posedge reset) begin
    if (reset) begin
        pstate <= P_SYNC;
        idx <= 0;
        crc <= 8'd0;
        seqno <= 8'd0;
        flags <= 4'd0;
        wd <= 0;
        tripped <= 1'b0;
        packets <= 16'd0;
        last_flags <= 4'd0;
        torque_update <= 1'b0;
        sending <= 1'b0;
        sidx <= 0;
        scrc <= 8'd0;
        tx_start <= 1'b0;
        tx_data <= 8'd0;
        for (i = 0; i < N; i = i + 1) prev[i] <= 16'sd0;
        for (i = 0; i < NB; i = i + 1) buffer[i] <= 8'd0;
    end else begin
        torque_update <= 1'b0;
        tx_start <= 1'b0;

        // watchdog: count clocks since the last good packet
        if (wd >= WD_LIMIT) begin
            if (!tripped) begin
                for (i = 0; i < N; i = i + 1) prev[i] <= 16'sd0;
                torque_update <= 1'b1;
            end
            tripped <= 1'b1;
        end else begin
            wd <= wd + 1'b1;
        end

        // ------------------------------------------------ packet parser
        case (pstate)
            P_SYNC: if (rx_valid && rx_data == SYNC_CMD) pstate <= P_SEQ;
            P_SEQ: if (rx_valid) begin
                seqno <= rx_data;
                crc <= crc8_step(8'd0, rx_data);
                idx <= 0;
                pstate <= P_DATA;
            end
            P_DATA: if (rx_valid) begin
                buffer[idx] <= rx_data;
                crc <= crc8_step(crc, rx_data);
                if (idx == NB - 1) pstate <= P_CRC;
                else idx <= idx + 1'b1;
            end
            P_CRC: if (rx_valid) begin
                if (rx_data != crc) begin
                    flags <= (tripped ? F_WATCHDOG : 4'd0) | F_CRC;
                    pstate <= P_RESP;
                end else begin
                    flags <= tripped ? F_WATCHDOG : 4'd0;
                    wd <= 0;
                    tripped <= 1'b0;
                    packets <= packets + 1'b1;
                    idx <= 0;
                    pstate <= P_PROC;
                end
            end
            P_PROC: begin                               // joint `idx`
                v  = $signed({buffer[2*idx+1], buffer[2*idx]});
                lo = $signed(LIMIT_LO[16*idx +: 16]);
                hi = $signed(LIMIT_HI[16*idx +: 16]);
                sl = $signed(SLEW[16*idx +: 16]);
                pv = prev[idx];
                jflags = 4'd0;
                if (v > hi) begin v = hi; jflags = jflags | F_CLAMP; end
                if (v < lo) begin v = lo; jflags = jflags | F_CLAMP; end
                d = v - pv;
                if (d > sl)  begin v = pv + sl; jflags = jflags | F_SLEW; end
                if (d < -sl) begin v = pv - sl; jflags = jflags | F_SLEW; end
                prev[idx] <= v[15:0];
                flags <= flags | jflags;
                if (idx == N - 1) begin
                    torque_update <= 1'b1;
                    pstate <= P_RESP;
                end else idx <= idx + 1'b1;
            end
            P_RESP: if (!sending) begin                 // hand over to the streamer
                sending <= 1'b1;
                sidx <= 0;
                scrc <= 8'd0;
                last_flags <= flags;
                pstate <= P_SYNC;
            end
            default: pstate <= P_SYNC;
        endcase

        // ------------------------------------------------ response streamer
        if (sending && !tx_busy && !tx_start) begin
            if (sidx == 0) begin
                tx_data <= SYNC_RSP;
            end else if (sidx == 1) begin
                tx_data <= seqno;
                scrc <= crc8_step(scrc, seqno);
            end else if (sidx < NB + 2) begin
                tx_data <= ((sidx - 2) & 1) ? prev[(sidx - 2) >> 1][15:8] : prev[(sidx - 2) >> 1][7:0];
                scrc <= crc8_step(scrc, ((sidx - 2) & 1) ? prev[(sidx - 2) >> 1][15:8]
                                                         : prev[(sidx - 2) >> 1][7:0]);
            end else if (sidx == NB + 2) begin
                tx_data <= {4'd0, last_flags};
                scrc <= crc8_step(scrc, {4'd0, last_flags});
            end else begin
                tx_data <= scrc;
            end
            tx_start <= 1'b1;
            if (sidx == RSP_LEN - 1) sending <= 1'b0;
            else sidx <= sidx + 1'b1;
        end
    end
end

endmodule
