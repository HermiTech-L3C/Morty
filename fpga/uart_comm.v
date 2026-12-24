`timescale 1ns/1ps
// UART link between the CPU block and the outside world (the original Morty demo path).
//
// Rewritten on uart_rx.v / uart_tx.v. The first version shared one baud counter between
// receive and transmit, sampled each bit at its edge instead of its middle, stored nine data
// bits into an eight-bit buffer and stopped transmitting after the first byte it received.
//
//   data_out        last byte received, zero-extended
//   uart_tx         streams data_in[7:0] continuously whenever the transmitter is free
//   error_flags[0]  a byte arrived without its stop bit (sticky until reset)
//   error_flags[1]  reserved (0)
module uart_comm #(
    parameter integer BAUD_RATE_DIV = 10417    // 100 MHz / 9600 baud
) (
    input  wire        clk,
    input  wire        reset,
    input  wire [31:0] data_in,
    output reg  [31:0] data_out,
    input  wire        uart_rx,
    output wire        uart_tx,
    output reg  [1:0]  error_flags
);

wire [7:0] rx_byte;
wire       rx_valid, rx_ferr, tx_busy;
reg        tx_start;

uart_rx #(.DIV(BAUD_RATE_DIV)) rx_i (.clk(clk), .reset(reset), .rx(uart_rx),
                                    .data(rx_byte), .valid(rx_valid), .frame_err(rx_ferr));
uart_tx #(.DIV(BAUD_RATE_DIV)) tx_i (.clk(clk), .reset(reset), .start(tx_start),
                                    .data(data_in[7:0]), .tx(uart_tx), .busy(tx_busy));

always @(posedge clk or posedge reset) begin
    if (reset) begin
        data_out <= 32'd0;
        error_flags <= 2'b00;
        tx_start <= 1'b0;
    end else begin
        tx_start <= !tx_busy && !tx_start;
        if (rx_valid) data_out <= {24'd0, rx_byte};
        if (rx_ferr) error_flags[0] <= 1'b1;
    end
end

endmodule
