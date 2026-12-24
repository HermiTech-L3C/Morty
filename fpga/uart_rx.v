`timescale 1ns/1ps
// 8N1 UART receiver with mid-bit sampling.
//
// DIV is clocks per bit (100 MHz / 1 Mbaud = 100; 100 MHz / 9600 baud = 10417). The line is
// sampled in the middle of the start bit (a glitch shorter than half a bit is ignored) and in
// the middle of every data and stop bit. `valid` pulses for one clock with `data`; a missing
// stop bit pulses `frame_err` instead.
module uart_rx #(
    parameter integer DIV = 100
) (
    input  wire       clk,
    input  wire       reset,
    input  wire       rx,
    output reg  [7:0] data,
    output reg        valid,
    output reg        frame_err
);

localparam [1:0] S_IDLE = 2'd0, S_START = 2'd1, S_DATA = 2'd2, S_STOP = 2'd3;
localparam integer CW = (DIV < 2) ? 1 : $clog2(DIV);

// Two-flop synchroniser: the line comes from outside this clock domain.
reg rx_meta, rx_sync;
always @(posedge clk or posedge reset) begin
    if (reset) begin
        rx_meta <= 1'b1;
        rx_sync <= 1'b1;
    end else begin
        rx_meta <= rx;
        rx_sync <= rx_meta;
    end
end

reg [1:0]    state;
reg [CW-1:0] count;
reg [2:0]    bitn;
reg [7:0]    shift;

always @(posedge clk or posedge reset) begin
    if (reset) begin
        state <= S_IDLE;
        count <= 0;
        bitn <= 3'd0;
        shift <= 8'd0;
        data <= 8'd0;
        valid <= 1'b0;
        frame_err <= 1'b0;
    end else begin
        valid <= 1'b0;
        frame_err <= 1'b0;
        case (state)
            S_IDLE: if (!rx_sync) begin
                state <= S_START;
                count <= 0;
            end
            S_START: if (count == DIV / 2 - 1) begin
                count <= 0;
                bitn <= 3'd0;
                state <= rx_sync ? S_IDLE : S_DATA;     // high again: a glitch
            end else count <= count + 1'b1;
            S_DATA: if (count == DIV - 1) begin
                count <= 0;
                shift <= {rx_sync, shift[7:1]};          // LSB first
                if (bitn == 3'd7) state <= S_STOP;
                bitn <= bitn + 1'b1;
            end else count <= count + 1'b1;
            S_STOP: if (count == DIV - 1) begin
                count <= 0;
                state <= S_IDLE;
                if (rx_sync) begin
                    data <= shift;
                    valid <= 1'b1;
                end else frame_err <= 1'b1;
            end else count <= count + 1'b1;
        endcase
    end
end

endmodule
