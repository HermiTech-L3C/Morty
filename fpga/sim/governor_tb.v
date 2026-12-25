// Testbench for the MGP governor: plays command packets from a stimulus file over the UART
// line and writes every response byte the governor sends back, for tests/test_fpga.py to compare
// with robots.mgp.GovernorModel. Run by hand:
//
//   python -m tools.mgp_stimulus --robot kestrel --out /tmp/stim.hex
//   iverilog -g2012 -DROBOT=governor_kestrel -DN_JOINTS=44 -o /tmp/tb.vvp \
//       fpga/uart_rx.v fpga/uart_tx.v fpga/governor.v fpga/governor_kestrel.v fpga/sim/governor_tb.v
//   vvp /tmp/tb.vvp +stim=/tmp/stim.hex +out=/tmp/rsp.hex
//
// Stimulus format (hex, one value per line): packet count, then for each packet a header word
// (bit 15: idle long enough to trip the watchdog first, bits 11:0: length) and its bytes.
`timescale 1ns/1ps
`ifndef ROBOT
`define ROBOT governor_kestrel
`endif
`ifndef N_JOINTS
`define N_JOINTS 44
`endif

module governor_tb;

localparam integer DIV = 8;               // clocks per bit, kept short for simulation
localparam integer WD = 40000;            // watchdog limit in clocks
localparam integer N = `N_JOINTS;
localparam integer RSP_LEN = 2 * N + 4;

reg clk = 1'b0;
reg reset = 1'b1;
reg rx = 1'b1;
wire tx;
wire [16*N-1:0] torque;
wire upd, tripped;
wire [3:0] flags;
wire [15:0] packets;

always #5 clk = ~clk;                     // 100 MHz

`ROBOT #(.DIV(DIV), .WD_LIMIT(WD)) dut (
    .clk(clk), .reset(reset), .uart_rx(rx), .uart_tx(tx), .torque(torque),
    .torque_update(upd), .last_flags(flags), .tripped(tripped), .packets(packets));

reg [15:0] stim [0:65535];
integer fin, fout, npk, p, k, ptr, len, got, waited, nread, word;
reg [7:0] b;
reg [8*256-1:0] stim_path, out_path;

task send_byte(input [7:0] v);
    integer i;
    begin
        rx = 1'b0;
        repeat (DIV) @(posedge clk);
        for (i = 0; i < 8; i = i + 1) begin
            rx = v[i];
            repeat (DIV) @(posedge clk);
        end
        rx = 1'b1;
        repeat (DIV) @(posedge clk);
    end
endtask

// receive one byte from the governor (sample mid-bit), with a timeout
task recv_byte(output [7:0] v, output integer ok);
    integer i, t;
    begin
        ok = 0;
        t = 0;
        while (tx == 1'b1 && t < 40 * DIV) begin @(posedge clk); t = t + 1; end
        if (tx == 1'b0) begin
            repeat (DIV / 2) @(posedge clk);
            for (i = 0; i < 8; i = i + 1) begin
                repeat (DIV) @(posedge clk);
                v[i] = tx;
            end
            repeat (DIV) @(posedge clk);      // stop bit
            ok = 1;
        end
    end
endtask

initial begin
    if (!$value$plusargs("stim=%s", stim_path)) stim_path = "stim.hex";
    if (!$value$plusargs("out=%s", out_path)) out_path = "rsp.hex";
    fin = $fopen(stim_path, "r");
    if (fin == 0) begin $display("FAIL: cannot open %0s", stim_path); $finish; end
    ptr = 0;
    while ($fscanf(fin, "%h\n", word) == 1) begin stim[ptr] = word; ptr = ptr + 1; end
    $fclose(fin);
    fout = $fopen(out_path, "w");
    repeat (4) @(posedge clk);
    reset = 1'b0;
    repeat (4) @(posedge clk);
    npk = stim[0];
    ptr = 1;
    for (p = 0; p < npk; p = p + 1) begin
        len = stim[ptr] & 16'h0FFF;
        if (stim[ptr][15]) begin
            repeat (WD + 100) @(posedge clk);
            if (!tripped) $display("FAIL: watchdog did not trip");
        end
        ptr = ptr + 1;
        fork
            begin
                for (k = 0; k < len; k = k + 1) send_byte(stim[ptr + k][7:0]);
            end
            begin
                // the response starts after the last command byte
                @(posedge dut.core.sending);
                for (got = 0; got < RSP_LEN; got = got + 1) begin
                    recv_byte(b, waited);
                    if (!waited) begin
                        $display("FAIL: response %0d stopped after %0d bytes", p, got);
                        got = RSP_LEN;
                    end else $fwrite(fout, "%02x\n", b);
                end
            end
        join
        ptr = ptr + len;
        $fwrite(fout, "--\n");
    end
    $fclose(fout);
    $display("governor_tb: %0d packets, %0d good", npk, packets);
    $finish;
end

endmodule
