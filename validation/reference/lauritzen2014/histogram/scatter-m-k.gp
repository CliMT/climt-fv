#set terminal pdf enhanced color "'Verdana,bold,20'"
set terminal postscript eps enhanced color  "'Verdana,bold,14'"
set out "scatter-m-k.eps"
set grid

set xrange [0.1:2.5]
set yrange [0.5:7]
set xlabel "{/Symbol Dl}_m" font ",20"
set ylabel "{/Symbol k}_2" font "Helvetica,30"
set title "minimal resolution versus convergence rate" font "Helvetica,26"

plot 'all.txt' using ($3):($5):($1) w p pt 10 ps 2 title "unlimited",'' using ($4):($7) w p pt 11 ps 2 title "shape-preserving"


