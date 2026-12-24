// Testbench for top_L.v (the original Morty CPU -> UART -> FPGA demo path).
// Sends three bytes at 9600 baud and checks that uart_comm receives each one intact.
//   iverilog -g2012 -o /tmp/top.vvp fpga/uart_rx.v fpga/uart_tx.v fpga/uart_comm.v \
//       fpga/cpu.v fpga/fpga.v fpga/top_L.v fpga/sim/testbench.v && vvp -n /tmp/top.vvp
`timescale 1ns/1ps
module testbench;

reg clk;
reg reset;
reg uart_rx;
wire uart_tx;
wire [31:0] debug_data_out;
integer errors = 0;

localparam integer BIT_NS = 104170;   // 10417 clocks of 10 ns: one bit at 9600 baud

top_level uut (
    .clk(clk),
    .reset(reset),
    .uart_rx(uart_rx),
    .uart_tx(uart_tx),
    .debug_data_out(debug_data_out)
);

// 100 MHz clock (period 10 ns)
initial begin
    clk = 0;
    forever #5 clk = ~clk;
end

task send_uart_byte(input [7:0] value);
    integer i;
    begin
        uart_rx = 0;                          // start bit
        #BIT_NS;
        for (i = 0; i < 8; i = i + 1) begin
            uart_rx = value[i];               // data bits, LSB first
            #BIT_NS;
        end
        uart_rx = 1;                          // stop bit
        #BIT_NS;
    end
endtask

task expect_byte(input [7:0] value);
    begin
        #2000;                                // let the receiver latch it
        if (uut.uart_instance.data_out[7:0] !== value) begin
            $display("FAIL: received %h, expected %h", uut.uart_instance.data_out[7:0], value);
            errors = errors + 1;
        end else $display("received %h", value);
    end
endtask

initial begin
    uart_rx = 1;                              // idle line
    reset = 1;
    #20;
    reset = 0;
    #50000;

    send_uart_byte(8'hAA); expect_byte(8'hAA); #200000;
    send_uart_byte(8'hCC); expect_byte(8'hCC); #200000;
    send_uart_byte(8'hF0); expect_byte(8'hF0); #200000;

    if (uut.uart_instance.error_flags[0]) begin
        $display("FAIL: framing error flagged");
        errors = errors + 1;
    end
    $display("debug_data_out: %h | CPU error %b | FPGA error %b | UART error %b",
             debug_data_out, debug_data_out[31:30], debug_data_out[29:28], debug_data_out[27:26]);
    if (errors == 0) $display("PASS");
    $finish;
end

endmodule
