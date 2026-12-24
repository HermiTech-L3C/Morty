`timescale 1ns/1ps
// 8N1 UART transmitter. Pulse `start` with `data` while `busy` is low; the line idles high.
module uart_tx #(
    parameter integer DIV = 100
) (
    input  wire       clk,
    input  wire       reset,
    input  wire       start,
    input  wire [7:0] data,
    output reg        tx,
    output wire       busy
);

localparam integer CW = (DIV < 2) ? 1 : $clog2(DIV);

reg [CW-1:0] count;
reg [3:0]    bitn;      // 0 start, 1..8 data, 9 stop
reg [7:0]    shift;
reg          active;

assign busy = active;

always @(posedge clk or posedge reset) begin
    if (reset) begin
        tx <= 1'b1;
        count <= 0;
        bitn <= 4'd0;
        shift <= 8'd0;
        active <= 1'b0;
    end else if (!active) begin
        if (start) begin
            shift <= data;
            active <= 1'b1;
            bitn <= 4'd0;
            count <= 0;
            tx <= 1'b0;                                  // start bit
        end
    end else if (count != DIV - 1) begin
        count <= count + 1'b1;
    end else begin
        count <= 0;
        if (bitn == 4'd9) begin
            active <= 1'b0;                              // stop bit done
        end else begin
            bitn <= bitn + 1'b1;
            if (bitn == 4'd8) tx <= 1'b1;                // stop bit
            else begin
                tx <= shift[0];
                shift <= {1'b0, shift[7:1]};
            end
        end
    end
end

endmodule
